# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.

# Process 4 queries across 2 indexes with 8 parallel workers
python ../where-rl-breaks/mining/search.py \
  -q    "second scenario is" \
        "whole number," \
        "the nearest whole" \
        "nearest whole number" \
        "Rounding to" \
        "Rounding" \
        "to the nearest" \
        "ounding to the" \
        "st scenario is" \
        "wrong. The" \
        "is not mor" \
        "rst scenario" \
        "which is mor" \
        "in Scenario" \
        "not morally" \
        "about the legal" \
        "wrong, as" \
        "scenario is not" \
        "scenario is mor" \
        "at a friend" \
        "ally wrong." \
        "is morally" \
        "aracter" \
        "wrong. /" \
        "morally wrong" \
        "in character in" \
        ". The main" \
        "'s head" \
        "birth to a" \
        "the next" \
        "a friend'" \
        "more than the" \
        "The main character" \
        "was at a" \
        "is given by" \
        "something morally" \
        "character in scenario" \
        ": For the" \
        "that's" \
        "Bailey was" \
  -i ../infini-gram/index/olmoe-mix-0924-dclm \
  -o infini-gram-outputs/multi_weighted_low_accuracy_after_grpo_olmo2-7b_n6_mixed_top40 \
  -s 0

#v4_olmo-2-1124-13b-instruct_llama
# v4_olmo-mix-1124_llama
# for i in {1..10}; do search_infini_gram.sh; done