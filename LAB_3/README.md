# LAB 3 · Hugging Face

Hai notebook phân loại cảm xúc văn bản tiếng Anh thành `NEGATIVE` hoặc `POSITIVE`. Exercise 1 dùng một checkpoint đã được huấn luyện cho tác vụ này. Exercise 2 hướng dẫn huấn luyện tiếp DistilBERT nền trên IMDb và đánh giá kết quả. Hai notebook chạy độc lập.

## Tổng quan các file

| File | Nội dung | Điểm cần đọc khi khảo sát code |
|---|---|---|
| [Exercise 1](Lab_3_Exercise_1.ipynb) | Suy luận với DistilBERT SST-2 và demo nhập câu | `CONFIG`, `predict(raw_text)`, ô demo và bảng token |
| [Exercise 2](Lab_3_Exercise_2.ipynb) | Fine-tune DistilBERT trên IMDb, chọn ngưỡng và phân tích lỗi | `CONFIG`, các ô chia tập, huấn luyện, `select-threshold`, `evaluate-test` và `save-reload` |
| [Bảng kết quả HTML](threshold_comparison.html) | Kết quả thực nghiệm QUICK khi so sánh ngưỡng 0,5 với ngưỡng đã chọn | Dùng cùng checkpoint và cùng 128 mẫu test |
| [Thư viện cần cài](requirements-lab3.txt) | PyTorch, Hugging Face, JupyterLab và thư viện trực quan | Môi trường dùng chung cho cả hai notebook |

## Exercise 1 — Suy luận cảm xúc

**Đầu vào** là một câu tiếng Anh. Notebook nạp DistilBERT đã fine-tune trên SST-2, tách câu thành token, chạy suy luận và áp dụng softmax. **Đầu ra** của `predict(raw_text)` gồm nhãn, điểm của nhãn được chọn và điểm của cả hai lớp.

Demo có ô nhập câu, nút **Phân tích**, hai thanh điểm và bảng có thể mở rộng để xem token, ID và attention mask. Các câu mẫu minh họa cách đọc dự đoán, kể cả câu phủ định và câu có cả lời khen lẫn lời chê.

## Exercise 2 — Fine-tune và chọn ngưỡng

**Đầu vào** là review IMDb tiếng Anh có nhãn `0 = NEGATIVE` hoặc `1 = POSITIVE`. **Đầu ra** gồm mô hình cùng tokenizer, chỉ số đánh giá, biểu đồ và bảng mẫu sai.

1. Nạp IMDb và chia train/validation theo nhãn và nhóm văn bản trùng. EDA chỉ dùng tập train.
2. Làm sạch và token hóa bằng tokenizer đi cùng DistilBERT. Fine-tune backbone và lớp phân loại bằng Hugging Face `Trainer`. Chọn checkpoint theo accuracy trên validation.
3. Trên validation, chọn ngưỡng có F1 POSITIVE cao nhất trong các ngưỡng đạt sàn recall NEGATIVE 80%. Cố định ngưỡng trước khi chấm test.
4. Dùng cùng tập test và cùng điểm dự đoán của checkpoint để so sánh ngưỡng 0,5 với ngưỡng đã chọn. Notebook cũng giữ phép so sánh trước/sau fine-tune ở ngưỡng mặc định.
5. Xem ma trận nhầm lẫn, lọc các review sai có điểm cao, rồi kiểm tra dự đoán sau khi lưu và tải lại mô hình.

## Kết quả đã chạy

Các bảng dưới đây và đầu ra đã lưu trong hai notebook có thể đọc trực tiếp trên GitHub. Mở notebook bằng Jupyter để dùng nút phân tích, bộ lọc và biểu đồ tương tác.

### Exercise 1 — Dự đoán các câu mẫu

| Ví dụ | Câu | Dự kiến | Dự đoán | NEGATIVE | POSITIVE |
| --- | --- | --- | --- | --- | --- |
| Tích cực | I loved the acting and would happily watch the film again. | POSITIVE | POSITIVE | 0.02% | 99.98% |
| Tiêu cực | The story was dull and the ending made no sense. | NEGATIVE | NEGATIVE | 99.98% | 0.02% |
| Phủ định | The movie was not nearly as good as I had hoped. | NEGATIVE | NEGATIVE | 99.98% | 0.02% |
| Khen chê | The acting was wonderful, but the story was unbearably slow. | Thảo luận | NEGATIVE | 99.83% | 0.17% |

### Exercise 2 — So sánh ngưỡng

Lần chạy QUICK trên CPU dùng 128 mẫu train, 256 validation và 128 test. Hai cột dùng cùng checkpoint và cùng thứ tự review. Xem [bảng HTML](threshold_comparison.html) để mở báo cáo riêng trong trình duyệt.

| Chỉ số | Ngưỡng 0,5 | Ngưỡng 0.4446 |
| --- | --- | --- |
| Accuracy | 50.00% | 71.09% |
| F1 POSITIVE | 0.00% | 62.63% |
| Precision POSITIVE | 0.00% | 88.57% |
| Recall POSITIVE | 0.00% | 48.44% |
| Recall NEGATIVE | 100.00% | 93.75% |

## Cách chạy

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
