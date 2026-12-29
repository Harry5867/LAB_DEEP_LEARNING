# Lab 1 · Phân loại FashionMNIST

Mở [Lab_1.ipynb](Lab_1.ipynb) trong VS Code có extension Jupyter. Từ thư mục LAB1, dùng Python 3.12 để tạo môi trường.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Chọn kernel của môi trường vừa tạo và chạy **Run All** với thư mục làm việc là LAB1. Lần đầu cần kết nối mạng để torchvision tải [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist) vào `data/`. Nếu đã có dữ liệu, đặt thư mục `FashionMNIST/raw/` trong `data/` trước khi chạy.

Notebook chứa mã Python, phần giải thích và bảng đối chiếu yêu cầu ở đầu bài. Hai lần thử dùng chung 54.000 ảnh train, 6.000 ảnh validation và seed 42. Giữ riêng 10.000 ảnh test để đánh giá sau khi chọn mô hình.

## Báo cáo ngắn

Mạng MLP trải ảnh xám 28 × 28 thành 784 giá trị, đi qua một lớp ẩn 128 nút với ReLU rồi trả về điểm cho 10 lớp. Cả hai lần chạy dùng SGD, CrossEntropyLoss, batch 128 và 5 epoch trên CPU. Chỉ learning rate thay đổi. Dữ liệu dùng bản FashionMNIST chuẩn đọc bằng torchvision 0.29.2. Không loại ảnh nào vì không phát hiện ảnh rỗng, sai kích thước hay trùng từng pixel.

| Learning rate | Epoch tốt nhất | Train loss | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 0,01 | 5 | 0,6088 | 0,6044 | 79,73% |
| 0,1 | 5 | 0,3959 | 0,4009 | 86,33% |

Với cùng số epoch, learning rate 0,1 giúp tăng **6,60 điểm phần trăm** trên validation. Loss của cấu hình 0,01 vẫn giảm ở cuối lần chạy. Cần chạy lâu hơn và thử thêm seed để biết khoảng cách này có giữ được hay không.

![Loss theo epoch ở hai tốc độ học](figures/loss.png)

Mô hình được chọn ở epoch 5 với learning rate 0,1. Sau khi tải lại, sai lệch logits lớn nhất trên batch kiểm tra là 0. Trên test, mô hình đạt **85,18%** (8.518/10.000 ảnh đúng), loss 0,4192.

![Bốn ảnh đúng ở hàng trên và bốn ảnh sai ở hàng dưới](figures/predictions.png)

Ảnh 12 và 21 minh họa hai chiều nhầm lẫn giữa Sneaker và Sandal. Trên toàn bộ tập test, lỗi gặp nhiều nhất lại là đoán Shirt thành T-shirt/top (210 ảnh). Xem mục 7–8 của notebook để đối chiếu các lỗi với ảnh và nhãn thật.

## Tệp được tạo khi chạy

- `best_mlp.pt` lưu trọng số, tên lớp, phép biến đổi và cấu hình đã chọn. Chạy lại từ đầu sẽ ghi đè tệp này. Dữ liệu và tệp trọng số chỉ lưu trên máy.
- [Đồ thị loss](figures/loss.png) và [ảnh dự đoán](figures/predictions.png) được xuất tại mục 5 và 7.
- Mục 6 dùng batch và logits tham chiếu từ quá trình huấn luyện để kiểm tra tệp đã lưu. Để chạy lại toàn bài, bắt đầu từ mục 1.

Tham khảo [PyTorch Quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html) và [hướng dẫn huấn luyện](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html).

### Giới hạn khi thử ảnh tự tạo

Khi thử riêng với một hình quần vẽ bằng đa giác xám trên nền đen, mạng trả về `T-shirt/top`. Đây là một ví dụ ngoài FashionMNIST. Accuracy trên test chỉ mô tả kết quả trên ảnh của bộ dữ liệu này. Có thể chạy đoạn sau sau mục 7 để thử lại.

```python
from PIL import ImageDraw

img = Image.new("L", (28, 28))
points = [(6, 2), (21, 2), (20, 26), (16, 26), (14, 10), (11, 26), (7, 26)]
ImageDraw.Draw(img).polygon(points, fill=200)
plt.imshow(img, cmap="gray")
plt.title(predict(img))
plt.show()
```
