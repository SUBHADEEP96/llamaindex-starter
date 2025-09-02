import os
from dotenv import load_dotenv
from llama_parse import LlamaParse
from llama_index.core import SimpleDirectoryReader
from llama_index.readers.pptx import PPTXReader
from llama_index.readers.image import ImageReader

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

file_extractor = {
    ".pdf": LlamaParse(api_key=os.getenv("LLAMA_PARSE_API_KEY")),
    ".pptx": PPTXReader(),
    ".jpg": ImageReader(),
    ".jpeg": ImageReader(),
    ".png": ImageReader(),
    ".gif": ImageReader(),
    ".bmp": ImageReader(),
    ".tiff": ImageReader(),
    ".webp": ImageReader(),
    ".svg": ImageReader(),
    ".heic": ImageReader(),
    ".heif": ImageReader(),
    ".avif": ImageReader(),
    ".jfif": ImageReader(),
    ".jpe": ImageReader(),
    ".jif": ImageReader(),
    ".dib": ImageReader(),
    ".raw": ImageReader(),
    ".cr2": ImageReader(),
    ".nef": ImageReader(),

}

documents = SimpleDirectoryReader(
    input_files=["your_file.pdf", "your_slide.pptx", "your_image.jpg"],
    file_extractor=file_extractor
).load_data()
