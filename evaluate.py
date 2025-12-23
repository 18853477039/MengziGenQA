import json
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from datasets import Dataset
from nltk.translate.bleu_score import corpus_bleu
from nltk.tokenize import word_tokenize
import nltk

# 下载nltk所需的资源
nltk.download('punkt_tab', quiet=True)
nltk.download('punkt', quiet=True)

def load_dataset(file_path):
    """加载数据集"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]
    return data

def preprocess_function(examples):
    """预处理函数"""
    # 构建输入文本：question + context
    inputs = [f"question: {q} context: {ctx}" for q, ctx in zip(examples['question'], examples['context'])]
    return {
        'input_text': inputs,
        'target': examples['answer']
    }

def compute_bleu(references, hypotheses):
    """计算BLEU指标"""
    # 确保所有句子都被正确分词
    references = [[word_tokenize(ref.lower()) for ref in refs] for refs in references]
    hypotheses = [word_tokenize(hyp.lower()) for hyp in hypotheses]
    
    # 计算BLEU-1到BLEU-4
    bleu1 = corpus_bleu(references, hypotheses, weights=(1.0, 0, 0, 0))
    bleu2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0))
    bleu3 = corpus_bleu(references, hypotheses, weights=(1/3, 1/3, 1/3, 0))
    bleu4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25))
    
    return {
        'BLEU-1': bleu1,
        'BLEU-2': bleu2,
        'BLEU-3': bleu3,
        'BLEU-4': bleu4
    }

def evaluate_model():
    """模型评价主函数"""
    print("正在加载模型和tokenizer...")
    
    # 加载模型和tokenizer
    model_path = "./trained_model"
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path)
    
    # 移动模型到GPU（如果可用）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    print(f"模型加载完成，使用设备: {device}")
    
    # 加载验证数据集
    print("正在加载验证数据集...")
    dev_data = load_dataset('/home/jishoukai/PycharmProjects/MengziGenQA/data/DuReaderQG/dev.json')
    dev_dataset = Dataset.from_list(dev_data)
    
    # 预处理验证数据集
    processed_dev = dev_dataset.map(preprocess_function, batched=True)
    
    print(f"验证数据集加载完成，共 {len(processed_dev)} 条样本")
    
    # 生成预测结果
    print("正在生成预测结果...")
    references = []
    hypotheses = []
    
    batch_size = 8
    for i in range(0, len(processed_dev), batch_size):
        batch = processed_dev[i:i+batch_size]
        
        # 对输入进行编码
        inputs = tokenizer(
            batch['input_text'],
            max_length=512,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        ).to(device)
        
        # 生成预测
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=64,
                num_beams=4,
                early_stopping=True
            )
        
        # 解码预测结果
        predicted_questions = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        # 收集结果
        for ref, hyp in zip(batch['target'], predicted_questions):
            references.append([ref])  # corpus_bleu需要列表的列表
            hypotheses.append(hyp)
        
        # 打印进度
        if (i + batch_size) % 100 == 0 or (i + batch_size) >= len(processed_dev):
            print(f"已处理 {i + batch_size} / {len(processed_dev)} 条样本")
    
    # 计算BLEU指标
    print("正在计算BLEU指标...")
    bleu_scores = compute_bleu(references, hypotheses)
    
    # 输出结果
    print("\n=== 评价结果 ===")
    for key, value in bleu_scores.items():
        print(f"{key}: {value:.4f}")
    
    # 保存预测结果
    print("\n正在保存预测结果...")
    with open('predictions.json', 'w', encoding='utf-8') as f:
        for ref, hyp in zip(references, hypotheses):
            f.write(json.dumps({
                'reference': ref[0],
                'prediction': hyp
            }, ensure_ascii=False) + '\n')
    
    print("预测结果已保存到 predictions.json")
    return bleu_scores

if __name__ == "__main__":
    evaluate_model()
