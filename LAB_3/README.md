# LAB 3 · Hugging Face

Hai notebook chạy độc lập và giải thích từng bước bằng tiếng Việt:

- [Exercise 1 — Phân tích cảm xúc](Lab_3_Exercise_1.ipynb) dùng DistilBERT SST-2 để thử câu tiếng Anh, xem bảng token và đọc điểm từng nhãn.
- [Exercise 2 — Fine-tune](Lab_3_Exercise_2.ipynb) huấn luyện DistilBERT trên IMDb, chọn checkpoint và ngưỡng trên validation, sau đó so sánh với ngưỡng 0,5 trên cùng tập test. Biểu đồ HTML và bảng lọc mẫu sai xuất hiện ngay trong notebook.
- [Bảng kết quả so sánh hai ngưỡng (HTML)](threshold_comparison.html) ghi lại lần chạy QUICK trên 128 mẫu test. Ngưỡng 0,4446 đạt F1 POSITIVE 62,63% và recall NEGATIVE 93,75%.

Trong môi trường Python từ 3.10, cài thư viện của LAB 3 rồi mở JupyterLab. Chạy các lệnh sau từ thư mục gốc repository:

```sh
cd LAB_3
python -m pip install -r requirements-lab3.txt
python -c "import torch; print(torch.__version__)"
python -m jupyter lab
```

Trong JupyterLab, chọn kernel thuộc môi trường Python vừa kiểm tra và chạy **Restart Kernel and Run All Cells**. Nếu Windows báo lỗi DLL khi import PyTorch, kiểm tra kernel đang chọn và cài PyTorch trong môi trường riêng trước khi chạy lại. Trên Colab, mở hoặc tải lên notebook và làm theo hướng dẫn cài đặt ở ô đầu.

Các bộ lọc và nút nhập câu cần kernel đang chạy. Biểu đồ Plotly lấy thư viện JavaScript qua mạng. Bảng HTML và kết quả dạng JSON có thể đọc riêng. GPU hữu ích cho Exercise 2 ở chế độ toàn bộ dữ liệu.

Exercise 2 mặc định chạy hai epoch với 128 mẫu train, 256 validation và 128 test. Đặt `CONFIG["quick"] = False` trong ô cấu hình và chạy lại để dùng các tập đầy đủ sau làm sạch. Test giữ nguồn IMDb chính thức và loại các review trùng với tập phát triển trước khi chấm điểm. File `test_results.json` lưu chỉ số nguồn để đối chiếu.

Mặc định, notebook chọn ngưỡng có F1 POSITIVE cao nhất trong số các ngưỡng giữ recall NEGATIVE ít nhất 80% trên validation. `CONFIG["min_recall_negative"]` điều chỉnh sàn này. Báo cáo trên test so sánh hai ngưỡng bằng cùng điểm dự đoán của checkpoint. Mở `threshold_comparison.html` để đọc bảng trong trình duyệt. Báo cáo, lịch sử huấn luyện và mô hình được lưu trong `runs/lab3/` tính từ thư mục làm việc của notebook.
