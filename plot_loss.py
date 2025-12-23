import json
import matplotlib.pyplot as plt
import numpy as np

def plot_loss_curve(trainer_state_path):
    # 读取训练日志
    with open(trainer_state_path, 'r') as f:
        trainer_state = json.load(f)
    
    log_history = trainer_state['log_history']
    
    # 分离训练损失和验证损失
    train_losses = []
    train_steps = []
    eval_losses = []
    eval_steps = []
    
    for entry in log_history:
        if 'loss' in entry:
            # 训练日志
            train_losses.append(entry['loss'])
            train_steps.append(entry['step'])
        elif 'eval_loss' in entry:
            # 验证日志
            eval_losses.append(entry['eval_loss'])
            eval_steps.append(entry['step'])
    
    # 设置中文字体，使用更可靠的方式
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.unicode_minus': False,
        'text.usetex': False,  # 禁用LaTeX渲染
    })
    
    # 改用英文标题和标签，避免中文乱码问题
    title = 'Model Training Loss Curve'
    xlabel = 'Training Steps'
    ylabel = 'Loss Value'
    train_label = 'Training Loss'
    eval_label = 'Validation Loss'
    
    # 创建画布
    plt.figure(figsize=(12, 6))
    
    # 绘制训练损失曲线
    plt.plot(train_steps, train_losses, label=train_label, color='blue', linewidth=2)
    
    # 绘制验证损失曲线
    plt.plot(eval_steps, eval_losses, label=eval_label, color='red', linewidth=2, marker='o', markersize=8)
    
    # 添加标题和标签
    plt.title(title, fontsize=16)
    plt.xlabel(xlabel, fontsize=14)
    plt.ylabel(ylabel, fontsize=14)
    
    # 添加图例
    plt.legend(fontsize=12)
    
    # 添加网格线
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 设置坐标轴刻度大小
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    
    # 自动调整布局
    plt.tight_layout()
    
    # 保存图像
    plt.savefig('loss_curve.png', dpi=300, bbox_inches='tight')
    
    # 显示图像
    plt.show()
    
    print(f"损失曲线已保存到 loss_curve.png")
    print(f"训练损失从 {train_losses[0]:.4f} 下降到 {train_losses[-1]:.4f}")
    print(f"验证损失从 {eval_losses[0]:.4f} 下降到 {eval_losses[-1]:.4f}")
    print(f"训练步数: {train_steps[-1]}")
    print(f"训练轮次: {trainer_state['epoch']}")

if __name__ == "__main__":
    trainer_state_path = '/home/jishoukai/PycharmProjects/MengziGenQA/results/checkpoint-5445/trainer_state.json'
    plot_loss_curve(trainer_state_path)
