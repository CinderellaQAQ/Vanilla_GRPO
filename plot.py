import sys
import json
import matplotlib.pyplot as plt


# json_file_path = './manual_grpo_model/checkpoint-500/trainer_state.json'
# save_file_path = './manual_grpo_model/training_metrics.jpg'
json_file_path = sys.argv[1]
save_file_path = sys.argv[2]

# 从JSON文件读取数据
with open(json_file_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 提取日志数据和指标名称
log_history = data['log_history']
steps = [entry['step'] for entry in log_history]
metrics = [
    'completions/mean_length', 'loss', 'reward', 'reward_std',
    'rewards/correctness_reward/mean', 'rewards/format_reward/mean'
]

# 创建2x4布局的子图
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
axes = axes.flatten()  # 将2x4的axes数组展平为1维

# 为每个指标绘制子图
for i, metric in enumerate(metrics):
    values = [entry[metric] for entry in log_history]
    axes[i].plot(steps, values)

    axes[i].set_title(metric.replace('_', ' ').capitalize())
    axes[i].set_xlabel('step')
    axes[i].set_ylabel(metric)
    axes[i].grid(True, alpha=0.7)

# 调整布局
plt.tight_layout()

# 保存为jpg图片
plt.savefig(save_file_path, dpi=200, bbox_inches='tight')
plt.close()

print(f"可视化完成，图片已保存为 'training_metrics.jpg'")