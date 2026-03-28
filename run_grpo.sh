#python manual_grpo.py > ./manual_grpo_qwen25_05B_instruct/training.log
#python plot.py ./manual_grpo_qwen25_05B_instruct/checkpoint-1000/trainer_state.json ./manual_grpo_qwen25_05B_instruct/training_metrics.jpg

#python trl_grpo.py > ./trl_grpo_qwen25_05B_instruct/training.log
#python plot.py ./trl_grpo_qwen25_05B_instruct/checkpoint-1000/trainer_state.json ./trl_grpo_qwen25_05B_instruct/training_metrics.jpg

#python trl_grpo.py > ./trl_grpo_qwen3_06B/training.log
#python plot.py ./trl_grpo_qwen3_06B/checkpoint-1000/trainer_state.json ./trl_grpo_qwen3_06B/training_metrics.jpg

#python trl_grpo.py > ./trl_grpo_qwen3_06B_base/training.log
#python plot.py ./trl_grpo_qwen3_06B_base/checkpoint-1000/trainer_state.json ./trl_grpo_qwen3_06B_base/training_metrics.jpg

python lora_trl_grpo.py > ./lora_trl_grpo_qwen3_14B/training.log
python plot.py ./lora_trl_grpo_qwen3_14B/checkpoint-1000/trainer_state.json ./lora_trl_grpo_qwen3_14B/training_metrics.jpg

#python unsloth_lora_grpo.py > ./unsloth_lora_grpo_qwen3_8B/training.log
