#!/usr/bin/env python3
"""
合并所有 LangChain 教程 Markdown 文件并生成 PDF
"""
import os
import re
import glob
from pathlib import Path

def get_sorted_md_files():
    """按文件名数字前缀排序获取所有 Markdown 文件"""
    md_files = glob.glob("*.md")
    # 过滤掉 README.md
    md_files = [f for f in md_files if f != "README.md"]
    # 按数字前缀排序
    def get_number(filename):
        match = re.match(r'(\d+)-', filename)
        return int(match.group(1)) if match else 9999
    return sorted(md_files, key=get_number)

def merge_markdown_files():
    """合并所有 Markdown 文件"""
    md_files = get_sorted_md_files()
    merged_content = []
    
    # 添加封面/标题页
    merged_content.append("# LangChain 中文教程（Python 版）\n\n")
    merged_content.append("> 本教程由 LangChain 官方 Python 文档翻译整理而成\n\n")
    merged_content.append("---\n\n")
    
    for md_file in md_files:
        print(f"正在处理: {md_file}")
        with open(md_file, 'r', encoding='utf-8') as f:
            content = f.read()
            # 在每个文件之间添加分页符（用于 PDF）
            merged_content.append(f"\n\n\\newpage\n\n")
            merged_content.append(content)
            merged_content.append("\n\n")
    
    return ''.join(merged_content)

def main():
    """主函数"""
    print("开始合并 Markdown 文件...")
    merged = merge_markdown_files()
    
    # 保存合并后的 Markdown 文件
    output_md = "LangChain-中文教程-完整版.md"
    with open(output_md, 'w', encoding='utf-8') as f:
        f.write(merged)
    print(f"已生成合并文件: {output_md}")
    
    # 尝试使用 markdown2pdf 或提示用户安装工具
    print("\n正在尝试生成 PDF...")
    try:
        import markdown
        from weasyprint import HTML, CSS
        from weasyprint.text.fonts import FontConfiguration
        
        # 将 Markdown 转换为 HTML
        html_content = markdown.markdown(merged, extensions=['extra', 'codehilite', 'tables'])
        
        # 添加样式
        html_doc = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <style>
                @page {{
                    size: A4;
                    margin: 2cm;
                }}
                body {{
                    font-family: "PingFang SC", "Microsoft YaHei", "SimSun", sans-serif;
                    line-height: 1.6;
                    color: #333;
                }}
                h1, h2, h3, h4, h5, h6 {{
                    color: #2c3e50;
                    margin-top: 1.5em;
                    margin-bottom: 0.5em;
                }}
                h1 {{
                    font-size: 2em;
                    border-bottom: 2px solid #3498db;
                    padding-bottom: 0.3em;
                }}
                h2 {{
                    font-size: 1.5em;
                    border-bottom: 1px solid #ecf0f1;
                    padding-bottom: 0.2em;
                }}
                code {{
                    background-color: #f4f4f4;
                    padding: 0.2em 0.4em;
                    border-radius: 3px;
                    font-family: "Consolas", "Monaco", monospace;
                }}
                pre {{
                    background-color: #f8f8f8;
                    border: 1px solid #ddd;
                    border-radius: 5px;
                    padding: 1em;
                    overflow-x: auto;
                }}
                pre code {{
                    background-color: transparent;
                    padding: 0;
                }}
                blockquote {{
                    border-left: 4px solid #3498db;
                    margin: 1em 0;
                    padding-left: 1em;
                    color: #7f8c8d;
                }}
                table {{
                    border-collapse: collapse;
                    width: 100%;
                    margin: 1em 0;
                }}
                th, td {{
                    border: 1px solid #ddd;
                    padding: 0.5em;
                    text-align: left;
                }}
                th {{
                    background-color: #3498db;
                    color: white;
                }}
            </style>
        </head>
        <body>
            {html_content}
        </body>
        </html>
        """
        
        # 生成 PDF
        HTML(string=html_doc).write_pdf("LangChain-中文教程-完整版.pdf")
        print("✅ PDF 生成成功: LangChain-中文教程-完整版.pdf")
        
    except ImportError as e:
        print(f"\n⚠️  缺少必要的库: {e}")
        print("\n请安装以下依赖:")
        print("  pip install markdown weasyprint")
        print("\n或者使用 pandoc:")
        print("  brew install pandoc  # macOS")
        print("  然后运行: pandoc LangChain-中文教程-完整版.md -o LangChain-中文教程-完整版.pdf")
        print(f"\n已生成合并的 Markdown 文件: {output_md}")
        print("你可以使用其他工具将其转换为 PDF")

if __name__ == "__main__":
    main()
