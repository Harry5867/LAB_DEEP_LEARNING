# Lab 1 · Phân loại FashionMNIST

Bài toán là dự đoán một trong 10 nhãn sản phẩm từ ảnh xám 28 × 28. [Notebook](Lab_1.ipynb) chứa mã Python và kết quả từng bước. Có thể xem trực tiếp mà không cần huấn luyện lại.

## Cách chạy

Mở [Lab_1.ipynb](Lab_1.ipynb) trong VS Code có extension Jupyter. Từ thư mục LAB1, dùng Python 3.12 để tạo môi trường.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Chọn kernel của môi trường vừa tạo và chạy **Run All** với thư mục làm việc là LAB1. Lần đầu cần kết nối mạng để torchvision tải [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist) vào `data/`. Notebook dùng đường dẫn HTTPS của Zalando. Để chạy ngoại tuyến sau khi cài thư viện, chép bốn tệp IDX đã giải nén vào `data/FashionMNIST/raw/`. Cần cả ảnh và nhãn cho hai tập `train` và `t10k`.

Bản kiểm tra dùng Windows, Python 3.12.9 và 4 luồng CPU. Dữ liệu chiếm khoảng 86 MB khi giữ cả tệp nén và tệp giải nén. Mạng học theo batch để giới hạn bộ nhớ. Hai cấu hình mất tổng cộng 82,7 giây để train và chạy validation trong lần kiểm tra này, chưa tính thời gian cài thư viện hay tải dữ liệu.

Hai lần thử dùng chung 54.000 ảnh train, 6.000 ảnh validation và seed 42. Giữ riêng 10.000 ảnh test để đánh giá sau khi chọn mô hình.

## Đối chiếu với mục 14.1 của [quy định nhóm](../AGENTS.md)

**Đề bài** yêu cầu tự xây dựng, huấn luyện và đánh giá mạng PyTorch trên FashionMNIST, thử thay đổi kiến trúc hoặc siêu tham số, vẽ loss, minh họa dự đoán và lưu rồi tải lại mô hình. Mã Python nằm trong notebook, kèm phần giải thích và nguồn tham khảo. Báo cáo ngắn và hai hình nằm bên dưới.

**Quy định bổ sung của nhóm** yêu cầu lấy validation từ train, giữ riêng test, dùng cùng cách chia và ghi seed khi so sánh. Đồ thị cần phân biệt hai đường loss và ghi rõ trục. Cần đối chiếu đầu ra trước và sau khi lưu, phân tích ảnh sai và hướng dẫn chạy lại.

**Lựa chọn của bài này** gồm MLP một lớp ẩn, SGD, batch 128, seed 42 và 5 epoch cho mỗi learning rate. Đây là cấu hình để so sánh trên CPU. Đề không đặt ngưỡng accuracy. Phần recall theo lớp giúp xác định nhóm ảnh khó nhận diện.

| Yêu cầu | Bằng chứng trong Lab 1 |
|---|---|
| Kiến thức nền và nguồn tham khảo | Mục 1–7 giải thích tensor, Dataset, transforms, DataLoader, mạng, autograd, SGD và lưu/tải. Hai hướng dẫn PyTorch ở đầu notebook. |
| Dữ liệu và tiền xử lý | Mục 1–2 có 10 ảnh mẫu, bảng nhãn, kiểm tra ảnh trống, trùng lặp, chia tập và batch 128 × 1 × 28 × 28. |
| Mô hình và vòng lặp tự viết | Mục 3–4 in kiến trúc, kiểm tra đầu ra 128 × 10, loss hữu hạn, thay đổi trọng số và bias, kiểm tra accuracy trên 4 nhãn. |
| Thử nghiệm, theo dõi và chọn mô hình | Mục 5 lưu cấu hình trước khi học, ghi 10 dòng kết quả cho 2 lần chạy, so sánh accuracy và vẽ loss. |
| Lưu, tải và đánh giá | Mục 6 đối chiếu logits trên cùng batch, kiểm tra checkpoint theo validation rồi đo accuracy trên test bằng eval và no_grad. |
| Trực quan hóa, phân tích lỗi và demo | Mục 7–8 có nhãn thật và dự đoán, thống kê cặp nhầm, ảnh tự vẽ và 3 trường hợp đầu vào sai. |
| Bàn giao | Notebook, báo cáo bên dưới, hai hình PNG và [danh sách thư viện](requirements.txt). |

## Báo cáo ngắn

Các số liệu và nhận xét dưới đây cũng như mục 8 của notebook mô tả lần chạy đã lưu. Nếu thay đổi cấu hình, hãy đối chiếu lại với kết quả mới ở mục 5–7 trước khi dùng báo cáo.

Mạng MLP trải ảnh xám 28 × 28 thành 784 giá trị, đi qua một lớp ẩn 128 nút với ReLU rồi trả về điểm cho 10 lớp. Cả hai lần chạy dùng SGD, CrossEntropyLoss, batch 128 và 5 epoch trên CPU. Chỉ learning rate thay đổi. Dữ liệu dùng bản FashionMNIST chuẩn đọc bằng torchvision 0.29.2. Bốn tệp IDX dùng trong lần đầu khớp từng byte với bản tải lại từ Zalando ngày 29/12/2026. Không loại ảnh nào vì không phát hiện ảnh rỗng, sai kích thước hay trùng từng pixel.

| Learning rate | Epoch tốt nhất | Train loss | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 0,01 | 5 | 0,6088 | 0,6044 | 79,73% |
| 0,1 | 5 | 0,3959 | 0,4009 | 86,33% |

Với cùng số epoch, learning rate 0,1 giúp tăng **6,60 điểm phần trăm** trên validation. Loss của cấu hình 0,01 vẫn giảm ở cuối lần chạy. Cần chạy lâu hơn và thử thêm seed để biết khoảng cách này có giữ được hay không.

![Loss theo epoch ở hai tốc độ học](figures/loss.png)

Mô hình được chọn ở epoch 5 với learning rate 0,1. Sau khi tải lại, sai lệch logits lớn nhất trên batch kiểm tra là 0. Trên test, mô hình đạt **85,18%** (8.518/10.000 ảnh đúng), loss 0,4192.

![Bốn ảnh đúng ở hàng trên và bốn ảnh sai ở hàng dưới](figures/predictions.png)

Ảnh 12 và 21 minh họa hai chiều nhầm lẫn giữa Sneaker và Sandal. Trên toàn bộ tập test, lỗi gặp nhiều nhất lại là đoán Shirt thành T-shirt/top (210 ảnh). Mạng chỉ nhận đúng 50% ảnh Shirt, trong khi tỷ lệ này ở Trouser là 96,6%. Riêng Shirt chiếm 500 trong số 1.482 lỗi. Xem mục 7–8 của notebook để đối chiếu các lỗi với ảnh và nhãn thật.

## Tệp được tạo khi chạy

- `data/config.json` ghi cấu hình chung của hai lần thử, gồm cách chia, seed, kiến trúc, siêu tham số và quy tắc chọn checkpoint.
- `best_mlp.pt` lưu trọng số, tên lớp, phép biến đổi và cấu hình đã chọn. Chạy lại từ đầu sẽ ghi đè tệp này. Dữ liệu và tệp trọng số chỉ lưu trên máy.
- [Đồ thị loss](figures/loss.png) và [ảnh dự đoán](figures/predictions.png) được xuất tại mục 5 và 7.
- Mục 6 dùng batch và logits tham chiếu từ quá trình huấn luyện để kiểm tra tệp đã lưu. Để chạy lại toàn bài, bắt đầu từ mục 1.

Tham khảo [PyTorch Quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html) và [hướng dẫn huấn luyện](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html).

### Giới hạn khi thử ảnh tự tạo

Khi thử riêng với một hình quần vẽ bằng đa giác xám trên nền đen, mạng trả về `T-shirt/top`. Đây là một ví dụ ngoài FashionMNIST. Accuracy trên test chỉ mô tả kết quả trên ảnh của bộ dữ liệu này. Xem hình và kết quả chạy ở cuối mục 7.
