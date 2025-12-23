import json
import torch
import os
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from datasets import Dataset

# 设置HTTP和HTTPS代理
os.environ['HTTP_PROXY'] = 'http://192.168.1.7:7890'
os.environ['HTTPS_PROXY'] = 'http://192.168.1.7:7890'
os.environ['ALL_PROXY'] = 'http://192.168.1.7:7890'

# 设置Hugging Face镜像源
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

def load_dataset(file_path):
    """加载数据集"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]
    return data

def preprocess_function(examples):
    """预处理函数"""
    # 构建输入文本：question + context
    inputs = [f"question: {q} context: {ctx}" for q, ctx in zip(examples['question'], examples['context'])]
    
    # 目标文本是answer
    targets = examples['answer']
    
    # 对输入和目标进行编码
    model_inputs = tokenizer(inputs, max_length=512, truncation=True, padding='max_length')
    
    # 对目标进行编码，注意要设置return_tensors='pt'和padding='max_length'
    labels = tokenizer(targets, max_length=64, truncation=True, padding='max_length', text_target=targets)
    
    # 将labels设置为model_inputs的一部分
    model_inputs['labels'] = labels['input_ids']
    return model_inputs

def main():
    global tokenizer
    
    # 1. 加载tokenizer和model
    model_name = "Langboat/mengzi-t5-base"
    print(f"正在加载模型: {model_name}")
    
    try:
        # 只在tokenizer加载时使用timeout参数
        tokenizer = T5Tokenizer.from_pretrained(model_name, timeout=30)
        print("Tokenizer加载成功")
        model = T5ForConditionalGeneration.from_pretrained(model_name)
        print("Model加载成功")
    except Exception as e:
        print(f"加载模型时出错: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 2. 加载数据集
    train_data = load_dataset('/home/jishoukai/PycharmProjects/MengziGenQA/data/DuReaderQG/train.json')
    dev_data = load_dataset('/home/jishoukai/PycharmProjects/MengziGenQA/data/DuReaderQG/dev.json')
    
    # 3. 转换为Dataset对象
    train_dataset = Dataset.from_list(train_data)
    dev_dataset = Dataset.from_list(dev_data)
    
    # 4. 预处理数据集
    tokenized_train = train_dataset.map(preprocess_function, batched=True)
    tokenized_dev = dev_dataset.map(preprocess_function, batched=True)
    
    # 5. 配置训练参数
    training_args = Seq2SeqTrainingArguments(
        output_dir='./results',
        eval_strategy='epoch',  # 较新版本中使用eval_strategy替代evaluation_strategy
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        weight_decay=0.01,
        save_total_limit=3,
        num_train_epochs=3,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        logging_dir='./logs',
        logging_steps=100,
    )
    
    # 6. 数据收集器
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    # 7. 创建Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_dev,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    
    # 8. 开始训练
    trainer.train()
    
    # 9. 保存模型
    trainer.save_model('./trained_model')
    tokenizer.save_pretrained('./trained_model')
    
    print("训练完成！模型已保存到 ./trained_model 目录。")

if __name__ == "__main__":
    main()
