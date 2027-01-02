# Lab 2 · Nhận diện mèo và chó

Mở [v4_final.ipynb](v4_final.ipynb) để học hoặc chạy bài. Mở [lab2v4.html](lab2v4.html) bằng trình duyệt để thuyết trình ngoại tuyến. Cả hai giữ kết quả lần chạy đầy đủ ngày 29/12/2026.

## Cấu trúc

Một ứng dụng Python chạy trong một kernel Jupyter. Notebook chọn thí nghiệm, thực hiện EDA, chia tập, gọi các mô-đun và vẽ biểu đồ. Mỗi mô-đun phụ trách một nhóm công việc.

| Mục | Mã nguồn | Dữ liệu đi qua |
|---|---|---|
| 1 | [config.py](catdog/config.py) | Chọn nguồn ảnh, phiên bản, nhãn, seed, thiết bị và cache |
| 2–3 | [data.py](catdog/data.py) | Đọc ảnh, kiểm tra trùng, biến đổi rồi tạo batch |
| 4 | [model.py](catdog/model.py) | Thay lớp cuối, khóa trọng số và khôi phục checkpoint |
| 5 | [training.py](catdog/training.py) | Nhận dữ liệu, ID và cấu hình, trả về kết quả validation và đường dẫn trọng số |
| 6 | [evaluation.py](catdog/evaluation.py) | Chấm mô hình đã chọn, thống kê lỗi và dự đoán ảnh mới |

Các mô-đun dùng chung cấu hình. Phần huấn luyện gọi phần dữ liệu và mô hình. Phần đánh giá nhận mô hình đã khôi phục, không phụ thuộc vào vòng lặp huấn luyện.

## Cách chạy

1. Giữ thư mục catdog cạnh notebook. Dùng kernel .lab2env trên máy này. Nếu tạo môi trường khác, cài PyTorch và torchvision phù hợp phần cứng trước rồi chạy `python -m pip install -r requirements.txt` trong LAB2.
2. Mở Jupyter và chọn kernel vừa cài. Lần đầu cần Internet để tải ảnh và trọng số nếu chưa có cache. Windows dùng 0 worker để tránh lỗi tiến trình con.
3. Chọn `QUICK = True` ở mục 1 để kiểm tra 8 cấu hình với 64 ảnh train, 32 validation, 32 test và 2 epoch. Giữ `False` để chạy 5 epoch trên tập đầy đủ. Chọn Restart Kernel rồi Run All sau khi sửa file Python.
4. Ô 5a chuẩn bị hàm. Ô 5b bắt đầu huấn luyện. Mỗi lần chạy từ đầu tạo thư mục riêng trong `runs_v4/`. Cuối notebook có lệnh mở TensorBoard của phiên đó.

## Đối chiếu kết quả

Phiên `full-20261229-165217-498285` dùng 6.399 ảnh train, 1.600 validation và 2.000 test Hugging Face. DenseNet121 ở epoch 5 đạt 98,875% validation và 99,10% test. Checkpoint nằm tại `runs_v4/full-20261229-165217-498285/C_densenet121/best.pt` trên máy này. Không đưa cache, checkpoint và log vào Git.

Báo cáo HTML và nhận xét trong notebook mô tả phiên đầy đủ đã lưu. Khi chạy thử, kết quả mới xuất hiện trong các ô code và thư mục phiên mới. Không dùng kết quả chạy thử để thay kết luận của phiên đầy đủ.
