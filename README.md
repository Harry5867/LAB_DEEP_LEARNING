# Lab 2 · Mạng nơ-ron huấn luyện sẵn

Mở [Lab_2.ipynb](Lab_2.ipynb) để thực hành phân loại ảnh CIFAR-10 bằng PyTorch. Notebook giải thích bằng tiếng Việt theo 7 bước trong đề.

## Cách chạy

Trên Google Colab, chọn File → Open notebook → GitHub, dán URL notebook trên nhánh Lab-2 và chọn GPU nếu có. Chạy các ô từ trên xuống.

Trên máy cá nhân, mở terminal trong thư mục chứa notebook và chạy

```sh
python -m pip install -r requirements.txt
python -m jupyter lab Lab_2.ipynb
```

Cần mạng lần đầu để tải CIFAR-10 và trọng số ImageNet. Mở terminal thứ hai trong cùng thư mục để xem biểu đồ trong lúc học.

```sh
tensorboard --logdir runs
```

Mở http://localhost:6006 và xem mục Scalars. Mỗi lần chạy có thư mục riêng trong runs. Tệp best.pt lưu mô hình tốt nhất theo độ chính xác kiểm định.

## Các thí nghiệm

| Lần | Mô hình | Tốc độ học | Ảnh mỗi lô | Phần được cập nhật |
|---|---|---:|---:|---|
| A | ResNet18 | 0.001 | 32 | Lớp cuối |
| B | DenseNet121 | 0.001 | 32 | Lớp cuối |
| C | ResNet18 | 0.0001 | 32 | Lớp cuối |
| D | ResNet18 | 0.001 | 16 | Lớp cuối |
| E | ResNet18 | 0.001 | 32 | Khối layer4 và lớp cuối |

Mặc định QUICK=True chạy 2 vòng với 512 ảnh học, 128 ảnh kiểm định và 256 ảnh kiểm tra. Để chạy đầy đủ, đặt QUICK=False rồi chạy lại toàn bộ notebook. Khi đó mỗi cấu hình học 5 vòng với 45.000 ảnh học, 5.000 ảnh kiểm định và 10.000 ảnh kiểm tra dành riêng cho mô hình được chọn. Nên dùng GPU cho chế độ này.
