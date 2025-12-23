import torch
import argparse
from transformers import T5Tokenizer, T5ForConditionalGeneration

class AnswerGenerator:
    def __init__(self, model_path="./trained_model"):
        """初始化答案生成器"""
        print(f"正在加载模型: {model_path}")
        self.tokenizer = T5Tokenizer.from_pretrained(model_path)
        self.model = T5ForConditionalGeneration.from_pretrained(model_path)
        
        # 移动模型到GPU（如果可用）
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        
        print(f"模型加载完成，使用设备: {self.device}")
    
    def generate_answer(self, question, context, max_length=64, num_beams=4):
        """生成答案
        
        Args:
            question: 问题文本
            context: 上下文文本
            max_length: 生成答案的最大长度
            num_beams: 束搜索的束数
            
        Returns:
            生成的答案文本
        """
        # 构建输入文本
        input_text = f"question: {question} context: {context}"
        
        # 编码输入
        inputs = self.tokenizer(
            input_text,
            max_length=512,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        ).to(self.device)
        
        # 生成答案
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True
            )
        
        # 解码生成结果
        generated_answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return generated_answer
    
    def batch_generate(self, data_list, max_length=64, num_beams=4):
        """批量生成答案
        
        Args:
            data_list: 包含question和context的字典列表
            max_length: 生成答案的最大长度
            num_beams: 束搜索的束数
            
        Returns:
            生成的答案列表
        """
        # 构建输入文本列表
        input_texts = [f"question: {item['question']} context: {item['context']}" for item in data_list]
        
        # 编码输入
        inputs = self.tokenizer(
            input_texts,
            max_length=512,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        ).to(self.device)
        
        # 生成答案
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True
            )
        
        # 解码生成结果
        generated_answers = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        return generated_answers

def main():
    """命令行接口"""
    parser = argparse.ArgumentParser(description="基于Mengzi-T5的答案生成器")
    parser.add_argument("--question", type=str, required=True, help="问题文本")
    parser.add_argument("--context", type=str, required=True, help="上下文文本")
    parser.add_argument("--model_path", type=str, default="./trained_model", help="模型路径")
    parser.add_argument("--max_length", type=int, default=64, help="生成答案的最大长度")
    parser.add_argument("--num_beams", type=int, default=4, help="束搜索的束数")
    
    args = parser.parse_args()
    
    # 初始化答案生成器
    ag = AnswerGenerator(args.model_path)
    
    # 生成答案
    answer = ag.generate_answer(
        question=args.question,
        context=args.context,
        max_length=args.max_length,
        num_beams=args.num_beams
    )
    
    # 输出结果
    print("\n=== 答案生成结果 ===")
    print(f"上下文: {args.context}")
    print(f"问题: {args.question}")
    print(f"生成答案: {answer}")

if __name__ == "__main__":
    # 示例用法
    # 1. 命令行使用：python predict.py --question "中国的首都是哪个城市" --context "北京是中国的首都"
    # 2. 代码中使用：
    #    ag = AnswerGenerator()
    #    answer = ag.generate_answer(question="中国的首都是哪个城市", context="北京是中国的首都")
    
    # 检查是否以命令行方式运行
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        # 交互式使用示例
        print("=== Mengzi-T5 答案生成器 ===")
        ag = AnswerGenerator()
        
        print("\n输入 'exit' 退出程序")
        while True:
            print("\n请输入问题:")
            question = input().strip()
            if question.lower() == 'exit':
                break
            
            print("请输入上下文:")
            context = input().strip()
            if context.lower() == 'exit':
                break
            
            # 生成答案
            answer = ag.generate_answer(question, context)
            
            # 输出结果
            print("\n=== 生成结果 ===")
            print(f"上下文: {context}")
            print(f"问题: {question}")
            print(f"生成答案: {answer}")
