# Lab 2 — Thiết kế pipeline phân loại ảnh mèo và chó

Tài liệu này ghi thiết kế và cách chấm cho bản Lab 2 mèo/chó. Bản đầu của repo dùng CIFAR-10. Bản hiện tại dùng Hugging Face, so sánh ResNet18, DenseNet121, VGG16 và hỗ trợ test ngoài nguồn từ Bing.

## 1. Xác định bài toán và yêu cầu nghiệp vụ

| Nội dung | Quyết định |
|---|---|
| Domain và người dùng | Thị giác máy tính cho ảnh thú cưng. Người dùng demo tải một ảnh và nhận nhãn dự đoán. |
| Đầu vào | Một ảnh tĩnh đọc được. Ảnh đúng phạm vi có chó hoặc mèo nhìn thấy được, thuộc một trong hai lớp. |
| Đầu ra | Mèo = 0, chó = 1. Demo có thể hiển thị điểm mô hình. Ảnh hỏng trả thông báo lỗi. |
| Mục tiêu | Phân loại đúng ảnh mới. Chọn cấu hình trên validation và dùng ảnh Bing độc lập để đo khả năng áp dụng sang nguồn ảnh khác. |
| Tiêu chí bàn giao | Có nguồn và phiên bản dữ liệu, cách chia lặp lại được, bảng so sánh ba mô hình, biểu đồ TensorBoard, ma trận nhầm lẫn và demo một ảnh. |
| Phạm vi và hạn chế | Đây là phân loại cả ảnh. Ảnh có cả hai loài, ảnh không có thú cưng và ảnh mơ hồ nằm ngoài phạm vi. Mô hình hai lớp vẫn có thể ép các ảnh này vào một nhãn. |

Khó khăn chính là khác giống, màu lông, tư thế, góc chụp, thiếu sáng, mờ, bị che và nền phức tạp. Nếu ảnh chó thường chụp ngoài trời còn ảnh mèo thường chụp trong nhà, mô hình có thể học theo nền. Đây là giả thuyết cần kiểm tra bằng ảnh sai. Đề chưa cho mức accuracy hay thời gian phản hồi tối thiểu, nên báo cáo số đo và đánh đổi, chưa gán ngưỡng đạt tùy ý.

## 2. Hai nhánh của pipeline

- **Nhánh dữ liệu** — Xác định bài toán → hiểu nguồn và cách thu ảnh → khám phá và làm sạch → thiết kế đầu vào → khóa phân chia train, validation và test.
- **Nhánh mô hình** — Xác định bài toán → tải và khảo sát kiến trúc → thay lớp cuối, freeze → huấn luyện → chọn bằng validation → đánh giá bằng test → phân tích lỗi.
- **Vòng cải thiện** — Lỗi dữ liệu hoặc mô hình → kiểm tra nguyên nhân → sửa có mục tiêu → đo lại → đóng gói và triển khai demo → dự đoán ảnh mới → theo dõi → thu phản hồi và cải thiện tiếp.

Thiết kế phép biến đổi ở nhánh dữ liệu trước khi chia. Chỉ áp dụng biến đổi ngẫu nhiên sau khi chia. Trong notebook hoàn chỉnh, giữ đủ 7 phần của slide theo thứ tự môi trường → tải mô hình → xem kiến trúc → điều chỉnh → dữ liệu → huấn luyện → đánh giá.

## 3. Thu thập dữ liệu và hiểu nhãn

| Tập | Nguồn | Vai trò |
|---|---|---|
| Train | 80% của split train Hugging Face sau làm sạch | Học trọng số, khoảng 6.400 ảnh nếu đủ 8.000 ảnh hợp lệ |
| Validation | 20% còn lại của split train Hugging Face | Chọn epoch và cấu hình, khoảng 1.600 ảnh nếu đủ 8.000 ảnh hợp lệ |
| Test chính | Ảnh mới tải qua Bing và gán nhãn thủ công | Chấm cuối trên nguồn khác, báo cáo số ảnh thực giữ lại |
| Test đối chiếu tùy chọn | Split test gốc Hugging Face, 2.000 ảnh trước kiểm tra | Đo tham chiếu cùng nguồn. Chấm sau khi khóa cấu hình, báo cáo riêng |

Hugging Face công bố bộ dữ liệu lấy từ Kaggle và đã lọc trùng, gồm 8.000 ảnh train và 2.000 ảnh test. Hai trường là `image` và `labels`, với mèo = 0, chó = 1. Kiểm tra lại schema và lưu phiên bản dữ liệu trước khi chạy. Con số 2.000 thuộc test gốc Hugging Face. [Dataset card](https://huggingface.co/datasets/Bingsu/Cat_and_Dog#dataset-summary).

### Những thông tin cần lưu để hiểu và kiểm tra dữ liệu

- **Từ điển dữ liệu** mô tả mỗi trường. Ví dụ `label=0` nghĩa là mèo, `source=bing` nghĩa là ảnh thuộc nguồn thu ngoài. Giữ cùng quy ước từ huấn luyện đến demo.
- **Quy tắc gán nhãn** mô tả ví dụ và ca biên. Chó bị che một phần nhưng vẫn nhận ra là chó được giữ. Ảnh có cả chó và mèo được ghi là ngoài phạm vi, kèm lý do.
- **Hồ sơ dữ liệu** lưu thống kê trước/sau làm sạch, vài ảnh minh họa phù hợp điều kiện sử dụng, ID các tập và lý do loại. Đây là cơ sở để truy lại một dự đoán sai hoặc giải thích vì sao số ảnh đã thay đổi.

### Thu test Bing

1. Chọn trước nhiều truy vấn cho mỗi lớp, ví dụ mèo/chó trong nhà, ngoài trời, ánh sáng yếu, góc nghiêng. Ghi truy vấn, ngày, nguồn, phiên bản công cụ và số ảnh tải được. Thử lô nhỏ trước vì kết quả tìm kiếm và khả năng tải có thể thay đổi. [bing_image_downloader](https://github.com/gurugaurav/bing_image_downloader).
2. Đặt mục tiêu thu thử **100 ảnh hợp lệ mỗi lớp** để có bài lab khả thi. Đây là mục tiêu thiết kế. Nếu ít ảnh hơn, báo cáo cỡ mẫu thực và tránh kết luận về chênh lệch nhỏ.
3. Người rà ảnh gán nhãn dựa trên ảnh, độc lập với dự đoán. Truy vấn “dog” chỉ gợi ý nhãn. Chốt tiêu chí loại trước khi chấm: ảnh hỏng, ảnh trùng, ảnh ngoài phạm vi như tranh, cả hai loài hoặc không có loài nào, và ảnh không xác định được nhãn. Giữ ảnh khó nếu vẫn xác định được loài.
4. Lưu bảng theo dõi gồm mã ảnh, URL nếu thu được, truy vấn, nhãn, tập, trạng thái và lý do loại. Chỉ dùng ảnh phù hợp với điều kiện sử dụng của nguồn. Giấy phép của công cụ tải ảnh và điều kiện sử dụng từng ảnh là hai việc riêng.
5. Kiểm tra trùng trong Bing và trùng với dữ liệu Hugging Face được dùng. Đối chiếu ảnh giống hệt và ảnh gần giống như bản thu nhỏ hoặc cắt mép. Rà thủ công cặp nghi trùng. Loại bản trùng khỏi test Bing và ghi lý do trước khi xem dự đoán.

**Phản biện:** Test Bing đo hiệu quả trên mẫu ảnh thu được theo các truy vấn đã chọn. Chất lượng ảnh, cách chụp và tỉ lệ hai lớp có thể khác ảnh người dùng thật. Nếu đánh giá trên tập cân bằng, ghi rõ cách lấy mẫu để người đọc hiểu ý nghĩa của accuracy.

## 4. Chuẩn bị dữ liệu và chia tập

| Bước | Làm gì và vì sao |
|---|---|
| 1. EDA (khám phá dữ liệu) | Đếm từng lớp, xem chiều rộng/cao, tỉ lệ khung và kênh màu. Xem khoảng 24–30 ảnh ngẫu nhiên có đại diện hai lớp. Ghi ví dụ sai nhãn, ảnh che khuất và nền dễ gây nhiễu. |
| 2. Làm sạch | Với nguồn train, mở và đọc ảnh, sửa nhãn sai đã xác nhận, loại ảnh hỏng hoặc ngoài phạm vi. Với test HF gốc, ghi ảnh hỏng bị loại và giữ ảnh khó. Với Bing, áp dụng quy tắc ở mục 3 trước khi khóa tập. |
| 3. Chia tập | Từ train HF đã làm sạch, chia 80/20 có phân tầng theo nhãn, seed 42 và lưu ID. Phân tầng là giữ gần giống tỉ lệ mèo/chó ở hai tập. Nếu giữ ảnh gần trùng hoặc biết nhiều ảnh cùng một cá thể, xếp cả nhóm vào cùng tập. |
| 4. Tiền xử lý | Dùng `torchvision.transforms`. Đưa về RGB và 224×224. Validation, test và demo dùng cùng phép đổi kích thước và cắt giữa cố định theo cấu hình trọng số. Kiểm tra ảnh bị mất con vật ở mép sau khi cắt. |
| 5. Đặc trưng đầu vào | Chuyển sang tensor, tức mảng số, với hình dạng 3×224×224. Chuẩn hóa ba kênh theo cấu hình checkpoint ImageNet. Mạng tự rút đặc trưng, chẳng hạn tổ hợp cạnh, hoa văn và hình dáng. Không cần tự đo tai hay màu lông. |
| 6. Tăng cường train | Cắt ngẫu nhiên nhẹ về 224×224, lật ngang, xoay nhẹ, rồi chuyển tensor và chuẩn hóa. Xem vài ảnh sau biến đổi để bảo đảm con vật vẫn nhìn thấy được. |
| 7. Tạo lô | `torch.utils.data.DataLoader` lấy nhiều mẫu mỗi lần. Ví dụ một batch đầy 32 ảnh có hình dạng 32×3×224×224 và 32 nhãn nguyên. Xáo trộn train, giữ thứ tự validation/test. |

Sau bước này kiểm tra số ảnh và số nhãn theo tập, ID không giao nhau, nhãn hợp lệ và một batch có kích thước đúng. Giữ cùng danh sách ID cho mọi thí nghiệm. [Torchvision transforms](https://docs.pytorch.org/vision/stable/transforms.html) · [PyTorch DataLoader](https://docs.pytorch.org/docs/stable/data.html).

## 5. Xây mô hình đã huấn luyện sẵn

- **Hugging Face Datasets** đọc dữ liệu; **Hugging Face Hub** cung cấp checkpoint; **timm** nạp mô hình và cấu hình tiền xử lý của trọng số; **PyTorch** định nghĩa và huấn luyện mạng. [Hướng dẫn timm](https://huggingface.co/docs/timm/quickstart).
- Dùng cùng họ checkpoint ImageNet-1K `tv_in1k` để giảm khác biệt do nguồn trọng số. Ghi chính xác phiên bản thư viện và mã checkpoint. [ResNet18](https://huggingface.co/timm/resnet18.tv_in1k) · [VGG16](https://huggingface.co/timm/vgg16.tv_in1k) · [DenseNet121](https://huggingface.co/timm/densenet121.tv_in1k).
- Slide minh họa `torchvision.models`. Thiết kế này dùng `timm` để đáp ứng yêu cầu mới, vẫn khảo sát và điều chỉnh pretrained model theo đúng các bước. `torchvision` đảm nhiệm transforms.
- Lớp có tên **`_mymodel`**, kế thừa **`torch.nn.Module`**. `torch.nn` là mô-đun chứa các lớp mạng. Trong `__init__`, tải kiến trúc và trọng số, freeze phần cũ, thay lớp cuối bằng lớp có hai đầu ra. `forward` trả về hai điểm thô (logits) cho mỗi ảnh, theo thứ tự mèo, chó.
- In cấu trúc và lớp cuối 1.000 đầu ra trước khi thay. Với ResNet18, ảnh → bộ rút đặc trưng → 512 số → lớp mới → 2 điểm → chọn điểm cao hơn. Lớp mới có 512 × 2 trọng số và 2 độ lệch, tổng 1.026 tham số học được. VGG16 và DenseNet121 có kích thước lớp cuối riêng, nên đọc kiến trúc và đếm thực tế.
- Freeze là khóa cập nhật trọng số. Sau khi chuyển sang chế độ train, đặt các phần đã freeze ở chế độ eval để BatchNorm giữ thống kê và Dropout trong phần cố định ngừng bỏ điểm ngẫu nhiên. Khi fine-tune qua thí nghiệm, mở `layer4` của ResNet18 và giữ các phần còn lại ở eval.

| Mô hình | Lý do thử |
|---|---|
| ResNet18 | Kiến trúc có kết nối tắt, làm mốc ban đầu vì tương đối nhẹ. |
| VGG16 | Các lớp tích chập xếp tuần tự, phần phân loại lớn. Kiểm tra mức cải thiện có xứng chi phí. |
| DenseNet121 | Các lớp dùng lại đặc trưng từ lớp trước. Đo thời gian và bộ nhớ thực vì ít tham số hơn chưa chắc suy luận nhanh hơn. |

## 6. Huấn luyện và so sánh công bằng

**Baseline** dùng ResNet18 đóng băng, CrossEntropyLoss, Adam, learning rate 0.001, batch size 32 và 5 epoch. Epoch là một lượt qua tập train. Mỗi batch tính logits → tính sai số → backward tính gradient → Adam cập nhật tham số được mở. CrossEntropyLoss nhận logits trực tiếp. Mỗi epoch chấm validation ở eval và tắt gradient, ghi loss và accuracy lên TensorBoard, lưu checkpoint tốt nhất.

| Đợt | Thay đúng một yếu tố | Đọc kết quả |
|---|---|---|
| 1. Kiến trúc | ResNet18, VGG16, DenseNet121. Cùng baseline, chỉ học lớp cuối. | So accuracy và loss validation, thời gian, bộ nhớ và độ nặng. |
| 2. Learning rate | ResNet18 với 0.01, 0.001, 0.0001. | So tốc độ giảm loss và độ dao động. Learning rate là độ lớn bước cập nhật. |
| 3. Batch | ResNet18 với 16, 32, 64. | So giây/epoch, ảnh/giây và chất lượng. Batch nhỏ có nhiều bước cập nhật hơn trong cùng 5 epoch. |
| 4. Fine-tune | ResNet18 freeze so với mở khối cuối, cùng LR 0.0001. Cả hai bắt đầu từ cùng checkpoint ImageNet và cùng cách khởi tạo lớp mới. | Đo lợi ích của việc cập nhật thêm khối cuối và chi phí tăng thêm. |

- Trước mỗi đợt, ghi dự đoán và lý do. Sau khi chạy, điền dữ liệu thực và giải thích chỗ khác dự đoán. Giữ seed, split, tiền xử lý và điều kiện đo nhất quán. Với thứ hạng sát nhau, chạy lại các ứng viên với thêm seed nếu đủ tài nguyên.
- Chọn checkpoint theo accuracy validation cao nhất. Nếu bằng nhau, ưu tiên validation loss thấp hơn, rồi thời gian dự đoán một ảnh thấp hơn trên cùng thiết bị và cấu hình đo. Ghi số tham số tổng/học được, kích thước checkpoint, thời gian huấn luyện và độ trễ suy luận. Đo độ trễ sau lượt làm nóng với cùng cách tính thời gian.
- Loss train giảm và validation tăng là dấu hiệu có thể quá khớp. Cân nhắc dừng sớm hoặc tăng đa dạng dữ liệu ở vòng sau. Loss dao động mạnh hoặc giảm chậm có thể liên quan đến learning rate, chất lượng dữ liệu hoặc batch. Đối chiếu thí nghiệm LR trước khi quy nguyên nhân.
- Hai dự đoán hợp lý là ResNet18 có chi phí thấp hơn VGG16 và fine-tune có thể giúp học đặc trưng phù hợp hơn. Cần số đo để xác nhận. Đợt 1 chỉ kết luận hiệu quả của từng mô hình với cùng quy trình thử, vì checkpoint có thể khác cách huấn luyện gốc.

## 7. Đánh giá cuối và phân tích lỗi

1. Khóa cấu hình, checkpoint, tiền xử lý và bộ test Bing trước khi chấm. Ba mô hình so chính trên validation. Chấm mô hình được chọn trên Bing. Nếu dùng cả test HF gốc, báo cáo thành hai cột riêng.
2. Báo accuracy (số đúng chia tổng), số mẫu mỗi lớp và ma trận nhầm lẫn 2×2. Hàng là nhãn thật, cột là nhãn đoán. Ô hàng mèo, cột chó đếm số mèo bị đoán thành chó. Báo thêm recall từng lớp, tức trong số ảnh thật của lớp đó, nhận đúng bao nhiêu.
3. Hiển thị ảnh đúng và sai, kèm nhãn thật và nhãn đoán. Ghi dấu hiệu quan sát như tối, mờ, bị che, góc lạ, nền nhiều vật hoặc nghi sai nhãn. Đếm lỗi trên tổng số ảnh của nhóm nếu có nhãn nhóm cho cả ảnh đúng. Ví dụ 8/20 ảnh tối sai là 40% lỗi trong nhóm ảnh tối.
4. Viết kết luận bằng số đo. Nêu mô hình dẫn đầu validation, hiệu quả trên Bing và đánh đổi thời gian/kích thước. Không suy ra nguyên nhân từ một ảnh sai. Ví dụ nghi mô hình học theo nền thì đối chiếu các ảnh cùng loài với nền khác. Nếu dùng lỗi Bing để chỉnh mô hình, vòng sau cần test Bing độc lập mới.

## 8. Triển khai, dự đoán và theo dõi

- **Deploy và demo** — Gói trọng số tốt nhất, tên kiến trúc, cấu hình biến đổi, thứ tự nhãn và phiên bản. Luồng demo là ảnh → kiểm tra đọc được → RGB và tiền xử lý → mô hình ở eval → nhãn và điểm. Hiển thị vài ảnh đúng, sai, ảnh hỏng và ảnh ngoài phạm vi.
- **Monitoring** — TensorBoard theo dõi lúc huấn luyện. Khi demo hoạt động, theo dõi theo ngày hoặc theo lô số lượt dự đoán, tỉ lệ ảnh hỏng, độ trễ và tỉ lệ dự đoán mỗi lớp. Đo accuracy hoặc ma trận nhầm lẫn khi có nhãn xác nhận từ người dùng.
- **Cải thiện** — Nếu nhóm ảnh thiếu sáng lỗi nhiều, rà nhãn rồi thu thêm ảnh tương tự cho train. Nếu ảnh ngoài phạm vi thường gặp, có thể nghiên cứu lớp “khác” hoặc cơ chế từ chối dự đoán và đánh giá riêng. Điểm cao của mô hình hai lớp vẫn có thể xuất hiện trên ảnh ngoài phạm vi.
- **Chu trình** — Phản hồi và biểu đồ → phân tích ảnh lệch hoặc lỗi → kiểm tra nguyên nhân → cập nhật train/validation → thử lại → chấm trên test độc lập → cập nhật demo nếu phiên bản mới hiệu quả hơn.

## 9. Hai notebook bàn giao

- **[Notebook hoàn chỉnh](Lab_2.ipynb)** — Đi qua toàn bộ pipeline, giải thích đầu vào và đầu ra từng bước, huấn luyện ba kiến trúc, ghi TensorBoard, báo cáo test và demo một ảnh.
- **[Notebook tự code](Lab_2_Tu_Code.ipynb)** — Mỗi phần mở đầu bằng câu hỏi và ví dụ nhỏ, rồi có ô trống để tự làm. Lộ trình là đọc một ảnh và nhãn → biến đổi một ảnh → tạo một batch → chạy đầu ra 2 điểm → cập nhật một batch → viết một epoch → đánh giá và đọc lỗi. Chỉ chuyển sang bước sau khi tự giải thích được bước trước.
