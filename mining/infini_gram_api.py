import requests
import pandas as pd
import tqdm
import difflib
import json
import os

out_dir = 'infini-gram-outputs'
os.makedirs(out_dir, exist_ok=True)
query = ' which is not possible OR is not possible' # "Let's correct OR solve it correctly OR still incorrect", "is OR are", ' which is not possible OR is not possible', 'Wait, OR WAIT'
file_name = 'not_possible_olmo-13b-instruct'
index_name = 'v4_olmo-2-1124-13b-instruct_llama' # 'v4_olmo-mix-1124_llama'

# # find locations of the documents containing the query
# payload = {
#     'index': index_name,
#     'query_type': 'find',
#     'query': query,
# }
# result = requests.post('https://api.infini-gram.io/', json=payload).json()
# print(result)

# exit(0)

# find locations of the documents containing the query
payload = {
    'index': index_name,
    # 'query_type': 'find',
    # 'query': '1. ',
    'query_type': 'find_cnf',
    # "max_clause_freq": 100000,
    # 'query': 'First, OR 1. ',
    # 'query': 'Step 1 OR STEP 1 OR step 1',
    'query': query,
}
result = requests.post('https://api.infini-gram.io/', json=payload).json()
print('find docs latency:', result['latency'])

with open(os.path.join(out_dir, f'{file_name}_find.json'), 'w') as f:
    json.dump(result, f, indent=4)

# with open(os.path.join(out_dir, 'step1_find.json'), 'r') as f:
#     result = json.load(f)

# retrieve the documents
docs = []
print('retrieve the documents...')
for shard_idx, ptrs in tqdm.tqdm(enumerate(result['ptrs_by_shard'])):
# for shard_idx, ptrs in tqdm.tqdm(enumerate(result['segment_by_shard'])):
    for ptr in ptrs:
    # for rank in range(ptrs[0], ptrs[1]):
        payload = {
            'index': index_name,
            # 'query_type': 'get_doc_by_rank',
            'query_type': 'get_doc_by_ptr',
            'query': query,
            's': shard_idx,
            'ptr': ptr,
            # 'rank': rank,
        }
        res = requests.post('https://api.infini-gram.io/', json=payload).json()
        # print(res['latency'])
        docs.append(res)

with open(os.path.join(out_dir, f'{file_name}_docs.json'), 'w') as f:
    json.dump(docs, f, indent=4)

# with open(os.path.join(out_dir, 'step1_docs.json'), 'r') as f:
#     docs = json.load(f)

print('format and deduplicate the documents...')
data = {'text': [], 'metadata': []}
prev_text = ''
for doc in tqdm.tqdm(docs):
    text = ''.join([span[0] for span in doc['spans']])
    if prev_text != '':
        matcher = difflib.SequenceMatcher(None, prev_text, text)
        if matcher.ratio() > 0.8:
            continue
    prev_text = text
    metadata = doc['metadata']
    data['text'].append(text)
    data['metadata'].append(metadata)

df = pd.DataFrame(data)
print("num data:", len(df))
df.to_parquet(os.path.join(out_dir, f'{file_name}.parquet'), index=False)