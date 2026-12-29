# Lab 1 · Phân loại FashionMNIST

Mở [Lab_1.ipynb](Lab_1.ipynb) trong VS Code có extension Jupyter. Từ thư mục LAB1, dùng Python 3.12 để tạo môi trường.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Chọn kernel của môi trường vừa tạo và chạy **Run All** với thư mục làm việc là LAB1. Lần đầu cần kết nối mạng để torchvision tải [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist) vào `data/`. Nếu đã có dữ liệu, đặt thư mục `FashionMNIST/raw/` trong `data/` trước khi chạy.

Notebook chứa mã Python, phần giải thích và bảng đối chiếu yêu cầu ở đầu bài. Hai lần thử dùng chung 54.000 ảnh train, 6.000 ảnh validation và seed 42. Giữ riêng 10.000 ảnh test để đánh giá sau khi chọn mô hình.
