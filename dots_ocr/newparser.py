from openai import OpenAI
from PIL import Image
import base64
from io import BytesIO


def image_to_base64(image_path):
    """将图片转换为 base64"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def simple_test():
    """简单测试"""
    client = OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="token-abc123"  # 任意值即可
    )

    # 测试图片路径
    image_path = "/Users/hebo/PycharmProjects/pythonProject_Multimodal_RAG/dots_ocr/testphone.jpeg"  # 替换为你的图片路径

    try:
        # 读取图片并转换为 base64
        base64_image = image_to_base64(image_path)

        response = client.chat.completions.create(
            model="/root/llms/rednote-hilab/dots.ocr",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        },
                        {
                            "type": "text",
                            "text": "<|img|><|imgpad|><|endofimg|>请分析这张图片中的文字内容"
                        }
                    ]
                }
            ],
            temperature=0.1
        )

        print("模型响应:")
        print(response.choices[0].message.content)

    except Exception as e:
        print(f"测试失败: {e}")


if __name__ == "__main__":
    simple_test()
