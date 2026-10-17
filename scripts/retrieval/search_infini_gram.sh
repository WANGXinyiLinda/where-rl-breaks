#!/bin/bash
#SBATCH --job-name=search_infini_gram_gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5_nodclm     # create a short name for your job
#SBATCH --output=logs/search_infini_gram_gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5_nodclm.log
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=8        # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --mem-per-cpu=8G         # memory per cpu-core (4G is default)
#SBATCH --time=24:00:00          # total run time limit (HH:MM:SS)

set -e
# Unbuffered stdout/stderr so progress and logs appear immediately (avoids deadlocks with ThreadPool in batch)
export PYTHONUNBUFFERED=1

# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.

# Process 4 queries across 2 indexes with 8 parallel workers
python mining/search.py \
  -q "which is incorrect" \
  "Let's correct" \
  "there's a mistake" \
  "doesn't make sense" \
  "However, let's" \
  "Let's recheck" \
  "have a negative number of" \
  "we'll round" \
  "can't have half" \
  "we know it takes" \
  "or a mistake in" \
  "because we can't" \
  "there's a misunderstanding" \
  "However, based on the" \
  "need to recheck the" \
  "be a mistake in" \
  -i ${INFINI_GRAM_INDEX_DIR}/olmoe-mix-0924-nodclm \
  -o infini-gram-outputs/gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5 \
  -w 8

# "Thus, the correct" \
#   "is described as" \
#   "life. Therefore," \
#   "ilerden hangisi" \
#   "This option suggests that" \
#   "unreliable" \
#   "author's surprise" \
#   "was not fully aware of" \
#   "didReceiveMemory" \
#   "The passage describes" \
#   "let's determine the" \
#   "that won the" \
#   "process is that" \
#   "in New York City," \
#   "that completes the" \
#   "is that the black" \
#   "new words is" \

# "we don't" \
#   "a fraction of" \
#   "the nearest whole number" \
#   "recheck the" \
#   "doesn't make sense" \
#   "to find the value" \
#   "total distance for the" \
#   "the week is the" \
#   "Set up the" \
#   "Elvis Presley" \
#   "Tiger Woods" \
#   "Neil Armstrong" \
#   "The Simpsons" \
#   "Dwight D. Eisenhower" \
#   "Jeremy Corbyn" \
#   "Great Expectations" \
#   "Marilyn Monroe" \
#   "Neville Chamberlain" \
#   "Gone with the Wind" \
#   "Vatican City" \

# "to calculate the area" \
#   "a negative number of" \
#   "Let's re" \
#   "recheck" \
#   ": we are given" \
#   "in the problem statement" \
#   "the nearest whole number" \
#   "recheck the steps" \
#   "since we can" \
#   "a mistake in the" \
#   "it seems there" \
#   "a fraction of a" \
#   "we set up" \
#   "find out how long" \
#   "set up the equation" \
#   "'t make sense" \

# "given matrix to reduced row" \
#   "Coulomb's law" \
#   "we will perform a series" \
#   "of the given matrix is: " \
#   "echelon form" \
#   "\Delta T" \
#   "inverse of a matrix" \
#   "we need to solve the" \
#   "is the gravitational constant" \
#   "general solution is:" \
#   "specific heat capacity of water" \

# "the given matrix" \
#   "\Delta T =" \
#   "Coulomb" \
#   "& \frac" \
#   "$ is the" \
#   "matrix, we" \
#   "The general" \
#   "\int" \
#   "the distance between" \
#   "'s constant" \
#   "pi r^" \
#   "change in temperature" \
#   "the magnitude" \

# "stitute back" \
#   "& \frac" \
#   "+ \sqrt" \
#   "matrix, we" \
#   "^T A" \
#   "a matrix," \
#   "is the original" \
#   "A^T" \
#   "= \cos" \

#  "Then, we" \
#     "of $A^T" \
#     "inverse of $A" \
#     "Next, we find" \
#     "Substitute back" \
#     "given matrix to reduced row" \
#     "echelon form," \
#     "the given matrix to reduced" \
#     "invert the given matrix to" \
#     "product of $A" \
#     "Then, the derivative of" \
#     "T$ and $A" \
#     "we find the inverse" \
#     "the given matrix is:" \

#v4_olmo-2-1124-13b-instruct_llama
# v4_olmo-mix-1124_llama
# for i in {1..10}; do search_infini_gram.sh; done