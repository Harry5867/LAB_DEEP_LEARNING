# Lab 2 · Phân loại ảnh mèo và chó

**Bắt đầu tự code:** [Mở bản Jupyter có note từng dòng](Lab_2_Tu_Code.ipynb).

- [Notebook hoàn chỉnh](Lab_2.ipynb) triển khai pipeline bảy bước.
- [Notebook tự code](Lab_2_Tu_Code.ipynb) gom code, giải thích từng dòng và bài tập vào một file. Chọn kernel .lab2env và chạy từng ô từ trên xuống.
- [Thiết kế bài toán](THIET-KE-PIPELINE-MEO-CHO.md) giải thích nghiệp vụ, cách thu ảnh và quyết định về dữ liệu.
- [Quy chuẩn dự án](../AGENTS.md), xem mục 14.2 cho Lab 2.

## Chạy notebook

Trong thư mục Lab 2, dùng Python tương thích với bản PyTorch đã cài. Lần đầu cần mạng để tải thư viện, dữ liệu và pretrained weights. Chạy lệnh sau, rồi chạy các ô theo thứ tự.

```sh
python -m pip install -r requirements.txt
python -m jupyter lab Lab_2.ipynb
```

Ở ô đầu, đặt MODE là quick để chạy kiểm tra 1 epoch trên 64 ảnh train, 32 validation và 32 test HF. Mặc định full chạy 5 epoch trên dữ liệu đầy đủ sau làm sạch. GPU phù hợp hơn cho chế độ full. Giữ vài GB trống cho cache và checkpoint, nhất là VGG16.

Mở TensorBoard trong terminal khác, cùng thư mục.

```sh
tensorboard --logdir runs
```

Mở http://localhost:6006. Mỗi lần chạy có một thư mục kèm validation.csv, test.json, biểu đồ, danh sách ID, audit.csv và thư mục từng cấu hình chứa config.json, history.csv, TensorBoard events, best.pt.

## Dữ liệu và test Bing

Notebook tải cả split qua Hugging Face Datasets. URL viewer chỉ để xem mẫu. Train/validation lấy từ split train theo tỉ lệ 80/20, seed 42. Split test HF giữ riêng để đối chiếu cùng nguồn. Nguồn Bing được đánh giá riêng khi có ảnh đã duyệt.

1. Dùng ô thu ảnh ở phụ lục notebook. Mỗi lô ghi ảnh và CSV ứng viên dưới data.
2. Mở từng ảnh, giữ ảnh chó hoặc mèo thật có nhãn xác định, kể cả ảnh tối hay bị che. Loại kết quả sai chủ đề, tranh, meme, ảnh hỏng và ảnh mơ hồ. Ghi lý do.
3. Lưu bản đã duyệt thành data/bing_manifest.csv. Cột bắt buộc gồm path, label, status, reason. Dùng status accepted với nhãn 0 hoặc 1 và rejected với lý do loại. Giữ thêm query, url và condition để truy lại nguồn.
4. Chạy phần 7 với checkpoint đã khóa. Notebook đối chiếu ảnh giống hệt và loại cả ứng viên Bing gần trùng theo dHash. dHash nhận biết nhiều bản thay kích thước nhưng có thể bỏ sót ảnh cắt khác biệt hoặc nhầm ảnh giống bố cục. Ảnh loại được ghi vào audit.csv.

Có thể bổ sung data/hf_review.csv với cột id, action, label, reason để sửa nhãn nguồn train đã xác minh hoặc loại ảnh ngoài phạm vi. Chỉ dùng action relabel hoặc drop. ID tính từ 0 trong split train của revision đã lưu.

## Đối chiếu AGENTS.md và bằng chứng

| Yêu cầu Lab 2 | Vị trí kiểm tra |
|---|---|
| Môi trường, pretrained, cấu trúc | Mục 1–3, phiên bản và cấu hình trọng số, đối chiếu lớp cuối của torchvision.models |
| Transfer learning | Mục 4, lớp _mymodel có 2 đầu ra, kiểm tra 1.026 tham số học của ResNet18 freeze |
| EDA, transforms, DataLoader | Mục 5, kích thước và ảnh mẫu, CSV phân chia, kiểm tra shape lô |
| Huấn luyện, siêu tham số | Mục 6, 8 cấu hình tạo 4 phép so sánh, config và bảng validation |
| TensorBoard | Mục 6, Loss và Accuracy theo epoch của train và validation |
| Test, sai số, demo | Mục 7, ma trận nhầm, ảnh đúng/sai, kiểm tra checkpoint tải lại và đầu vào hỏng |

So sánh mô hình theo validation trước khi chấm test. Kết quả quick chỉ dùng kiểm tra luồng. Phân tích nguyên nhân bằng ảnh và số đo; chạy full trước khi kết luận độ chính xác hoặc kiến trúc nào phù hợp nhất.

## Khảo sát dữ liệu đã chạy

Bản dữ liệu đã kiểm tra có revision 77396f1031920d1c116ec6d63ac397ff6aa492d3. Split train gốc có 4.000 ảnh mèo và 4.000 ảnh chó. Sau kiểm tra ảnh còn 4.000 ảnh mèo và 3.999 ảnh chó. Ảnh rộng 57–1.050 pixel, cao 41–768 pixel.

Trong bảng xem 24 ảnh, ảnh 7655 có chó sau hàng rào, ảnh 6069 chụp chó trong ánh sáng yếu và ảnh 3033 có mèo ở góc tối. Đây là các ví dụ về điều kiện khó. Mẫu xem nhanh vẫn cho phép nhận diện loài, nên giữ ảnh.

Hai lượt tải Bing theo 8 truy vấn thu được 36 tệp. Sau khi xem, không có ảnh đạt quy tắc duyệt. Phần lớn sai chủ đề. Một tệp có chó là meme chèn chữ. Các quyết định loại nằm trong data/bing_manifest.csv ở bản làm việc, bên ngoài Git theo .gitignore. Do đó chưa có điểm test Bing.

## Kết quả chạy nhanh trên CPU

PyTorch 2.16.0, torchvision 0.29.2, timm 1.0.32 và datasets 5.2.0. Mỗi cấu hình học 1 epoch từ 64 ảnh train và chấm cùng 32 ảnh validation. Đã đọc lại đủ 4 chuỗi loss/accuracy trong log TensorBoard của cả 8 cấu hình. Bằng chứng lưu cục bộ trong runs/quick-20261228-135845-698574.

| Cấu hình | Accuracy validation | Loss validation | Giây học | Checkpoint MB |
|---|---:|---:|---:|---:|
| B_vgg16 | 93.75% | 0.300 | 19.81 | 537.09 |
| C_densenet121 | 81.25% | 0.582 | 3.18 | 28.39 |
| D_lr_0.01 | 71.88% | 0.562 | 1.63 | 44.78 |
| H_fine_tune | 71.88% | 0.594 | 1.94 | 44.78 |
| F_batch16 | 50.00% | 0.713 | 1.65 | 44.78 |
| A_resnet18 | 28.12% | 0.861 | 1.57 | 44.78 |
| G_batch64 | 25.00% | 0.939 | 1.53 | 44.78 |
| E_lr_0.0001 | 18.75% | 1.027 | 1.58 | 44.78 |

VGG16 đạt 30/32 trên validation và 32/32 trên mẫu test HF sau khi chọn bằng validation. Ma trận nhầm lẫn test có 16 mèo và 16 chó được nhận đúng. Demo đã tải lại checkpoint, dự đoán một ảnh mèo và trả lỗi đúng với dữ liệu ảnh hỏng.

VGG16 dẫn đầu accuracy trong lượt này. DenseNet121 thấp hơn 4 dự đoán đúng trên validation nhưng dùng checkpoint khoảng 28 MB so với 537 MB của VGG16. ResNet18 chạy nhanh hơn trong điều kiện đo này. Fine-tune đạt 23/32, so với 6/32 của bản freeze ở cùng LR 0.0001. Batch 16 đạt 16/32, batch 32 đạt 9/32 và batch 64 đạt 8/32. Với 64 ảnh train, ba batch size tương ứng 4, 2 và 1 lần cập nhật. Sự khác biệt đó và cỡ mẫu nhỏ giới hạn khả năng kết luận. Chưa chạy full hoặc có test Bing hợp lệ.
