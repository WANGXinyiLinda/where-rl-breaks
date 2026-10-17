import argparse
# import requests
import pandas as pd
import tqdm
import difflib
import json
import os
import gzip
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from queue import Empty, PriorityQueue
from threading import Lock
from urllib.parse import urlparse
from typing import Callable, List, Optional, Tuple

from infini_gram.engine import InfiniGramEngine
from transformers import AutoTokenizer

# Constants
API_URL = 'https://api.infini-gram.io/'

# Default values
DEFAULT_MAX_DISP_LEN = 2000
DEFAULT_BATCH_SIZE = 10000
DEFAULT_OUT_DIR = 'infini-gram-outputs'
DEFAULT_INDEXES = ['v4_olmo-mix-1124_llama']
DEFAULT_WORKERS = 1
DEFAULT_SMALL_JOB_THRESHOLD = 0  # 0 = auto (median segment count)


@dataclass
class QueryJob:
    """State for a single query-index retrieval job."""
    query: str
    index_name: str
    file_name: str
    out_dir: str
    result: dict
    write_lock: Lock = field(default_factory=Lock)
    shard_count: int = 0
    docs_buffer: List[dict] = field(default_factory=list)
    completed_ranks: int = 0
    finished: bool = False

    @property
    def total_segments(self) -> int:
        return count_total_segments(self.result)


@dataclass(order=True)
class RankWorkItem:
    """One rank retrieval task; lower priority tuple values run first."""
    priority: Tuple[int, ...]
    shard_idx: int = field(compare=False)
    rank: int = field(compare=False)
    job: QueryJob = field(compare=False)
    max_disp_len: int = field(compare=False)
    batch_size: int = field(compare=False)


def count_total_segments(result: dict) -> int:
    """Count total document ranks to retrieve for a find result."""
    return sum(ptrs[1] - ptrs[0] for ptrs in result.get('segment_by_shard', []))


def compute_small_job_threshold(jobs: List[QueryJob], threshold: int) -> int:
    """Resolve the small/large job cutoff. threshold=0 uses the median segment count."""
    if threshold > 0:
        return threshold
    counts = sorted(job.total_segments for job in jobs if job.total_segments > 0)
    if not counts:
        return 0
    mid = len(counts) // 2
    if len(counts) % 2 == 1:
        return counts[mid]
    return counts[mid - 1]


def iter_job_ranks(job: QueryJob):
    """Yield (shard_idx, rank) pairs for a job in retrieval order."""
    for shard_idx, ptrs in enumerate(job.result.get('segment_by_shard', [])):
        for rank in range(ptrs[0], ptrs[1]):
            yield shard_idx, rank


def sanitize_filename(name: str) -> str:
    """Sanitize a string to be used as a filename."""
    # Replace problematic characters with underscores
    sanitized = re.sub(r'[<>:"/\\|?*\s]', '_', name)
    # Remove leading/trailing underscores and limit length
    sanitized = sanitized.strip('_')[:100]
    return sanitized


def get_hostname(url: str) -> str | None:
    """Extract hostname from a URL."""
    parsed_url = urlparse(url)
    return parsed_url.hostname


def compute_domain_frequency(data: dict) -> dict:
    """Compute frequency of domains in the metadata."""
    domain_frequency = {}
    for metadata in data['metadata']:
        try:
            metadata_parsed = json.loads(metadata.strip())
            domain = get_hostname(metadata_parsed['metadata']['metadata']['url'])
            if domain:
                domain_frequency[domain] = domain_frequency.get(domain, 0) + 1
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return domain_frequency


def write_results(docs: List[dict], shard_count: int, out_dir: str, file_name: str):
    """Write documents to files, deduplicate, and compute statistics."""
    if not docs:
        print(f'No documents to write for shard {shard_count}')
        return
    
    # Write raw docs
    with open(os.path.join(out_dir, f'{file_name}_docs_{shard_count}.json'), 'w') as f:
        json.dump(docs, f, indent=4)
    
    print(f'Deduplicating documents in shard {shard_count}...')
    data = {'text': [], 'metadata': []}
    prev_text = ''
    
    with gzip.open(os.path.join(out_dir, f'{file_name}_dedup_{shard_count}.json.gz'), "wt", encoding="utf-8") as f:
        for doc in tqdm.tqdm(docs, desc=f'Dedup shard {shard_count}'):
            # try:
            #     text = ''.join([span[0] for span in doc['spans']])
            # except (KeyError, TypeError):
            #     continue
            text = doc['text']
                
            if prev_text:
                matcher = difflib.SequenceMatcher(None, prev_text, text)
                if matcher.ratio() > 0.8:
                    continue
            if text:
                prev_text = text
                data['text'].append(text)
                data['metadata'].append(doc.get('metadata', ''))
                f.write(json.dumps({'text': text, 'metadata': doc.get('metadata', '')}) + "\n")

    df = pd.DataFrame(data)
    print(f"Shard {shard_count}: {len(df)} documents after deduplication")
    df.to_parquet(os.path.join(out_dir, f'{file_name}_dedup_{shard_count}.parquet'), index=False)
    
    # Write domain frequency
    domain_freq = compute_domain_frequency(data)
    with open(os.path.join(out_dir, f'{file_name}_domain_frequency_{shard_count}.json'), 'w') as f:
        json.dump(domain_freq, f, indent=4)


def find_documents(engine: InfiniGramEngine, tokenizer: AutoTokenizer, query: str) -> dict:
    """Find locations of documents containing the query."""
    # payload = {
    #     'index': index_name,
    #     'query_type': 'find',
    #     'query': query,
    # }
    # result = requests.post(API_URL, json=payload).json()
    input_ids = tokenizer.encode(query)
    return engine.find(input_ids=input_ids)


def flush_job_buffer(job: QueryJob):
    """Write any buffered documents for a single job."""
    if job.docs_buffer:
        write_results(job.docs_buffer, job.shard_count, job.out_dir, job.file_name)
        job.shard_count += 1
        job.docs_buffer = []


def retrieve_one_rank(
    engine: InfiniGramEngine,
    tokenizer: AutoTokenizer,
    item: RankWorkItem,
    on_job_finished: Optional[Callable[[QueryJob], None]] = None,
):
    """Retrieve a single document rank and buffer it for batched writes."""
    res = engine.get_doc_by_rank(
        s=item.shard_idx, rank=item.rank, max_disp_len=item.max_disp_len
    )
    res['text'] = tokenizer.decode(res['token_ids'])
    job = item.job
    finished_job = None
    with job.write_lock:
        job.docs_buffer.append(res)
        if len(job.docs_buffer) >= item.batch_size:
            write_results(job.docs_buffer, job.shard_count, job.out_dir, job.file_name)
            job.shard_count += 1
            job.docs_buffer = []
        job.completed_ranks += 1
        if job.completed_ranks >= job.total_segments and not job.finished:
            flush_job_buffer(job)
            job.finished = True
            finished_job = job

    if finished_job is not None and on_job_finished is not None:
        on_job_finished(finished_job)


def build_rank_queue(
    jobs: List[QueryJob],
    max_disp_len: int,
    batch_size: int,
    small_job_threshold: int = DEFAULT_SMALL_JOB_THRESHOLD,
) -> Tuple[PriorityQueue, int, int, int]:
    """Build a priority queue with two scheduling tiers.

    Small jobs (segment count <= threshold) are fully drained first, smallest
    to largest. Large jobs are round-robin interleaved so they progress at a
    similar pace; shorter large jobs naturally drop out as they finish.

    Returns:
        (work_queue, threshold, num_small_jobs, num_large_jobs)
    """
    work_queue = PriorityQueue()
    threshold = compute_small_job_threshold(jobs, small_job_threshold)
    small_jobs = sorted(
        (job for job in jobs if 0 < job.total_segments <= threshold),
        key=lambda job: job.total_segments,
    )
    large_jobs = sorted(
        (job for job in jobs if job.total_segments > threshold),
        key=lambda job: job.total_segments,
    )

    for job_order, job in enumerate(small_jobs):
        for rank_index, (shard_idx, rank) in enumerate(iter_job_ranks(job)):
            work_queue.put(
                RankWorkItem(
                    priority=(0, job.total_segments, job_order, rank_index),
                    shard_idx=shard_idx,
                    rank=rank,
                    job=job,
                    max_disp_len=max_disp_len,
                    batch_size=batch_size,
                )
            )

    if large_jobs:
        rank_lists = [list(iter_job_ranks(job)) for job in large_jobs]
        max_rounds = max(len(ranks) for ranks in rank_lists)
        for round_idx in range(max_rounds):
            for job_idx, job in enumerate(large_jobs):
                if round_idx < len(rank_lists[job_idx]):
                    shard_idx, rank = rank_lists[job_idx][round_idx]
                    work_queue.put(
                        RankWorkItem(
                            priority=(1, round_idx, job_idx, shard_idx, rank),
                            shard_idx=shard_idx,
                            rank=rank,
                            job=job,
                            max_disp_len=max_disp_len,
                            batch_size=batch_size,
                        )
                    )

    return work_queue, threshold, len(small_jobs), len(large_jobs)


def retrieval_worker(
    engine: InfiniGramEngine,
    tokenizer: AutoTokenizer,
    work_queue: PriorityQueue,
    progress_bar: Optional[tqdm.tqdm] = None,
    on_job_finished: Optional[Callable[[QueryJob], None]] = None,
):
    """Drain rank tasks from the shared queue until empty."""
    while True:
        try:
            item = work_queue.get(block=False)
        except Empty:
            break
        try:
            retrieve_one_rank(engine, tokenizer, item, on_job_finished)
        finally:
            work_queue.task_done()
            if progress_bar is not None:
                progress_bar.update(1)


def flush_remaining_docs(jobs: List[QueryJob]):
    """Write any buffered documents that did not reach batch_size."""
    for job in jobs:
        with job.write_lock:
            flush_job_buffer(job)


def mark_job_finished(
    job: QueryJob, on_job_finished: Optional[Callable[[QueryJob], None]] = None
):
    """Mark a zero-segment job as finished and invoke the callback."""
    with job.write_lock:
        if job.finished:
            return
        job.finished = True
    if on_job_finished is not None:
        on_job_finished(job)


def retrieve_documents(engine: InfiniGramEngine, tokenizer: AutoTokenizer, 
                       result: dict, out_dir: str, file_name: str,
                       max_disp_len: int = DEFAULT_MAX_DISP_LEN, 
                       batch_size: int = DEFAULT_BATCH_SIZE):
    """Retrieve all documents matching the query from the index (sequential)."""
    job = QueryJob(
        query='',
        index_name='',
        file_name=file_name,
        out_dir=out_dir,
        result=result,
    )
    for shard_idx, ptrs in enumerate(result.get('segment_by_shard', [])):
        print(f'  Shard {shard_idx}: {ptrs[0]} - {ptrs[1]}')
        for rank in tqdm.tqdm(range(ptrs[0], ptrs[1]), desc=f'Shard {shard_idx}'):
            retrieve_one_rank(
                engine,
                tokenizer,
                RankWorkItem(
                    priority=(0, 0, shard_idx, rank),
                    shard_idx=shard_idx,
                    rank=rank,
                    job=job,
                    max_disp_len=max_disp_len,
                    batch_size=batch_size,
                ),
            )
    flush_remaining_docs([job])


def find_and_setup(
    engine: InfiniGramEngine,
    tokenizer: AutoTokenizer,
    query: str,
    index_name: str,
    base_out_dir: str,
) -> Optional[QueryJob]:
    """Run find for one query-index pair and persist the find result."""
    query_safe = sanitize_filename(query)
    index_safe = sanitize_filename(index_name)
    file_name = f'{query_safe}_{index_safe}'
    out_dir = os.path.join(base_out_dir, index_safe, query_safe)

    if os.path.exists(out_dir) and os.listdir(out_dir):
        print(f'Skipping (output exists): {out_dir}')
        return None

    print(f'Finding: Query="{query}" | Index="{index_name}"')
    result = find_documents(engine, tokenizer, query)
    if 'error' in result:
        raise RuntimeError(f'Error finding documents: {result["error"]}')

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f'{file_name}_find.json'), 'w') as f:
        json.dump(result, f, indent=4)

    return QueryJob(
        query=query,
        index_name=index_name,
        file_name=file_name,
        out_dir=out_dir,
        result=result,
    )


def process_query_index(engine: InfiniGramEngine, tokenizer: AutoTokenizer, 
                        query: str, index_name: str, base_out_dir: str,
                        max_disp_len: int = DEFAULT_MAX_DISP_LEN, 
                        batch_size: int = DEFAULT_BATCH_SIZE, 
                        sleep_secs: float = 0) -> Tuple[str, str, bool, str]:
    """Process a single query against a single index.
    
    Returns:
        Tuple of (query, index_name, success, message)
    """
    # Create sanitized file name
    query_safe = sanitize_filename(query)
    index_safe = sanitize_filename(index_name)
    file_name = f'{query_safe}_{index_safe}'
    
    # Create output directory for this query-index combination
    out_dir = os.path.join(base_out_dir, index_safe, query_safe)
    # check if the output directory is non-empty
    if os.path.exists(out_dir) and os.listdir(out_dir):
        print(f'Output directory is not empty: {out_dir}')
        return (query, index_name, True, f'Output directory is not empty: {out_dir}')
    
    print(f'\n{"="*60}')
    print(f'Processing: Query="{query}" | Index="{index_name}"')
    print(f'Output directory: {out_dir}')
    print(f'{"="*60}')
    
    # Find documents
    print('Finding documents...')
    try:
        result = find_documents(engine, tokenizer, query)
    except Exception as e:
        error_msg = f'Error finding documents: {e}'
        print(error_msg)
        return (query, index_name, False, error_msg)
    
    if 'error' in result:
        error_msg = f'Error finding documents: {result["error"]}'
        print(error_msg)
        return (query, index_name, False, error_msg)
    
    # if 'message' in result and result['message'] == 'Forbidden':
    #     error_msg = f'Forbidden search'
    #     print(error_msg)
    #     if sleep_secs > 0:
    #         print(f'Sleeping for {sleep_secs} seconds...')
    #         time.sleep(sleep_secs)
    #     return (query, index_name, False, error_msg)
    
    # print(f'Find docs latency: {result.get("latency", "N/A")}')
    total_segments = sum(ptrs[1] - ptrs[0] for ptrs in result.get("segment_by_shard", []))
    # print(f'Total segments: {total_segments}')
    
    # Save find result
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f'{file_name}_find.json'), 'w') as f:
        json.dump(result, f, indent=4)
    
    if sleep_secs > 0:
        print(f'Sleeping for {sleep_secs} seconds...')
        time.sleep(sleep_secs)
    
    # Retrieve documents
    try:
        retrieve_documents(engine, tokenizer, result, out_dir, file_name, max_disp_len, batch_size)
        if sleep_secs > 0:
            print(f'Sleeping for {sleep_secs} seconds...')
            time.sleep(sleep_secs)
    except Exception as e:
        error_msg = f'Error retrieving documents: {e}'
        print(error_msg)
        return (query, index_name, False, error_msg)
    
    print(f'Completed: Query="{query}" | Index="{index_name}"')
    return (query, index_name, True, f'Retrieved {total_segments} segments')


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Search multiple queries across multiple infini-gram indexes.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single query and index
  python infini_gram.py -q "Simplifying, " -i v4_olmo-mix-1124_llama

  # Multiple queries and indexes (processed in parallel)
  python infini_gram.py -q "Simplifying, " "Wait, OR WAIT" -i v4_olmo-mix-1124_llama v4_rpj_llama_s4

  # With custom output directory, batch size, and 8 parallel workers
  python infini_gram.py -q "Step 1: " "Step 2: " -i v4_olmo-mix-1124_llama -o my-outputs --batch-size 5000 -w 8
        """
    )
    
    parser.add_argument(
        '-q', '--queries',
        type=str,
        nargs='+',
        required=True,
        help='One or more query strings to search for'
    )
    
    parser.add_argument(
        '-i', '--indexes',
        type=str,
        nargs='+',
        default=DEFAULT_INDEXES,
        help=f'One or more index names to search in (default: {DEFAULT_INDEXES})'
    )
    
    parser.add_argument(
        '-o', '--output-dir',
        type=str,
        default=DEFAULT_OUT_DIR,
        help=f'Base output directory (default: {DEFAULT_OUT_DIR})'
    )
    
    parser.add_argument(
        '--max-disp-len',
        type=int,
        default=DEFAULT_MAX_DISP_LEN,
        help=f'Maximum display length for retrieved documents (default: {DEFAULT_MAX_DISP_LEN})'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f'Number of documents to accumulate before writing to disk (default: {DEFAULT_BATCH_SIZE})'
    )
    
    parser.add_argument(
        '-w', '--workers',
        type=int,
        default=DEFAULT_WORKERS,
        help=f'Number of parallel workers for find/retrieve phases (default: {DEFAULT_WORKERS})'
    )
    
    parser.add_argument(
        '-s', '--sleep',
        type=float,
        default=0,
        help='Seconds to sleep between each process_query_index call (default: 0). When > 0, tasks run sequentially.'
    )

    parser.add_argument(
        '--small-job-threshold',
        type=int,
        default=DEFAULT_SMALL_JOB_THRESHOLD,
        help=(
            'Segment-count cutoff for small vs large job scheduling (default: 0 = '
            'auto, uses median segment count). Small jobs finish first; large jobs '
            'are interleaved round-robin.'
        ),
    )
    
    return parser.parse_args()


def main():
    """Main function to process all query-index combinations."""
    args = parse_args()
    
    queries = args.queries
    indexes = args.indexes
    base_out_dir = args.output_dir
    max_disp_len = args.max_disp_len
    batch_size = args.batch_size
    workers = args.workers
    sleep_secs = args.sleep
    small_job_threshold = args.small_job_threshold
    
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf", 
                                              add_bos_token=False, add_eos_token=False) # the tokenizer should match that of the index you load below
    engine = InfiniGramEngine(index_dir=indexes, eos_token_id=tokenizer.eos_token_id) # please replace index_dir with the local directory where you store the index
    
    os.makedirs(base_out_dir, exist_ok=True)
    
    total_combinations = len(queries) * len(indexes)
    
    print(f'Processing {len(queries)} queries across {len(indexes)} indexes')
    print(f'Total combinations: {total_combinations}')
    print(f'Parallel workers: {workers}')
    if sleep_secs > 0:
        print(f'Sleep between calls: {sleep_secs}s (sequential mode)')
    print(f'Output directory: {base_out_dir}')
    print(f'Max display length: {max_disp_len}')
    print(f'Batch size: {batch_size}')
    
    # Save configuration
    config = {
        'queries': queries,
        'indexes': indexes,
        'max_disp_len': max_disp_len,
        'batch_size': batch_size,
        'workers': workers,
        'sleep': sleep_secs,
        'small_job_threshold': small_job_threshold,
    }
    with open(os.path.join(base_out_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)
    
    # Build list of all query-index combinations
    tasks = [(query, index_name) for index_name in indexes for query in queries]
    
    results = []
    if sleep_secs > 0:
        # Sequential mode: run one process_query_index at a time with sleep between
        for i, (query, index_name) in enumerate(tasks, 1):
            try:
                result = process_query_index(
                    engine, tokenizer,
                    query, index_name, base_out_dir, max_disp_len, batch_size, sleep_secs
                )
                results.append(result)
                _, _, success, message = result
                status = "SUCCESS" if success else "FAILED"
                print(f'\n[{i}/{total_combinations}] {status}: Query="{query}" | Index="{index_name}"')
            except Exception as e:
                results.append((query, index_name, False, str(e)))
                print(f'\n[{i}/{total_combinations}] EXCEPTION: Query="{query}" | Index="{index_name}" - {e}')
    else:
        jobs: List[QueryJob] = []

        # Phase 1: parallel find across all query-index combinations
        print('\nPhase 1: Finding documents across all queries...')
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_task = {
                executor.submit(
                    find_and_setup, engine, tokenizer, query, index_name, base_out_dir
                ): (query, index_name)
                for query, index_name in tasks
            }
            for i, future in enumerate(as_completed(future_to_task), 1):
                query, index_name = future_to_task[future]
                try:
                    job = future.result()
                    if job is None:
                        results.append(
                            (query, index_name, True, 'Output directory already populated')
                        )
                    else:
                        jobs.append(job)
                        print(
                            f'[{i}/{total_combinations}] Found {job.total_segments} segments: '
                            f'Query="{query}" | Index="{index_name}"'
                        )
                except Exception as e:
                    results.append((query, index_name, False, str(e)))
                    print(
                        f'[{i}/{total_combinations}] FIND FAILED: '
                        f'Query="{query}" | Index="{index_name}" - {e}'
                    )

        # Phase 2: shared retrieval queue; smallest jobs dequeued first
        if jobs:
            jobs.sort(key=lambda job: job.total_segments)
            results_lock = Lock()

            def on_job_finished(job: QueryJob):
                with results_lock:
                    results.append(
                        (
                            job.query,
                            job.index_name,
                            True,
                            f'Retrieved {job.total_segments} segments',
                        )
                    )
                print(f'Completed: Query="{job.query}" | Index="{job.index_name}"')

            zero_segment_jobs = [job for job in jobs if job.total_segments == 0]
            for job in zero_segment_jobs:
                mark_job_finished(job, on_job_finished)

            retrieval_jobs = [job for job in jobs if job.total_segments > 0]
            total_ranks = sum(job.total_segments for job in retrieval_jobs)
            if retrieval_jobs:
                work_queue, threshold, num_small, num_large = build_rank_queue(
                    retrieval_jobs, max_disp_len, batch_size, small_job_threshold
                )
                threshold_label = (
                    str(threshold) if small_job_threshold > 0 else f'{threshold} (median)'
                )
                print(
                    f'\nPhase 2: Retrieving {total_ranks} segments across '
                    f'{len(retrieval_jobs)} jobs ({workers} workers)...'
                )
                print(
                    f'  Schedule: {num_small} small jobs finish first '
                    f'(<= {threshold_label} segments), then {num_large} large jobs '
                    f'interleaved round-robin'
                )
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    with tqdm.tqdm(total=total_ranks, desc='Retrieving') as progress_bar:
                        retrieval_futures = [
                            executor.submit(
                                retrieval_worker,
                                engine,
                                tokenizer,
                                work_queue,
                                progress_bar,
                                on_job_finished,
                            )
                            for _ in range(workers)
                        ]
                        for future in retrieval_futures:
                            future.result()
    
    # Summary
    print(f'\n{"="*60}')
    print('All queries processed!')
    print(f'Results saved to: {base_out_dir}/')
    
    successful = sum(1 for r in results if r[2])
    failed = len(results) - successful
    print(f'Successful: {successful}/{total_combinations}')
    if failed > 0:
        print(f'Failed: {failed}/{total_combinations}')
        print('\nFailed tasks:')
        for query, index_name, success, message in results:
            if not success:
                print(f'  - Query="{query}" | Index="{index_name}": {message}')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()