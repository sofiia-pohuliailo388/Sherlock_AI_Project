import os
import json
import re
from config import Config
from unstructured.partition.auto import partition 
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DataProcessor:
    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    def clean_text(self, text):
        text = re.sub(r'\.\.+', '.', text)
        text = re.sub(r'\s+', ' ', text)   
        return text.strip()

    def process_files(self):
        all_chunks = []
        
        if not os.path.exists(Config.DATA_PATH):
            os.makedirs(Config.DATA_PATH)
            print(f"Папка {Config.DATA_PATH} створена. Поклади туди файли!")
            return

        for filename in os.listdir(Config.DATA_PATH):
            file_path = os.path.join(Config.DATA_PATH, filename)
            print(f"--- Обробка: {filename} ---")

            try:
                elements = partition(filename=file_path)
                full_text = "\n".join([str(el) for el in elements])
                cleaned_text = self.clean_text(full_text)
                chunks = self.splitter.split_text(cleaned_text)
                
                for chunk in chunks:
                    all_chunks.append({
                        "chunk": chunk,
                        "metadata": {"src_file": filename}
                    })
            except Exception as e:
                print(f"Помилка у файлі {filename}: {e}")

  
        with open(Config.OUTPUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=4)
        
        print(f"\nУспіх! Створено чанків: {len(all_chunks)}")
        print(f"Перевір файл: {Config.OUTPUT_JSON}")

if __name__ == "__main__":
    processor = DataProcessor()
    processor.process_files()