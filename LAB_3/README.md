# LAB 3 · Hugging Face

Hai notebook chạy độc lập và giải thích từng bước bằng tiếng Việt:

- [Exercise 1 — Phân tích cảm xúc](Lab_3_Exercise_1.ipynb) dùng DistilBERT SST-2 để xem token hóa và dự đoán câu tiếng Anh.
- [Exercise 2 — Fine-tune](Lab_3_Exercise_2.ipynb) huấn luyện DistilBERT trên IMDb, chọn checkpoint bằng validation, đánh giá trên test và kiểm tra mô hình sau khi tải lại.

Trong môi trường Python từ 3.10, cài thư viện của LAB 3 rồi mở JupyterLab. Chạy các lệnh sau từ thư mục gốc repository:

```sh
cd LAB_3
python -m pip install -r requirements-lab3.txt
python -m jupyter lab
```

Trên Colab, mở hoặc tải lên notebook, làm theo hướng dẫn cài thư viện trong notebook rồi chạy các ô từ trên xuống. Cần Internet trong lần chạy đầu tiên. GPU hữu ích cho Exercise 2 ở chế độ toàn bộ dữ liệu.

Exercise 2 mặc định chạy hai epoch với 128 mẫu train, 64 validation và 128 test. Đặt `QUICK = False` và chạy lại toàn bộ notebook để dùng các tập đầy đủ sau làm sạch. Kết quả trên tập con cần được ghi kèm số mẫu. Cấu hình, lịch sử huấn luyện, kết quả test và mô hình được lưu trong `runs/lab3/` tính từ thư mục làm việc của notebook.
