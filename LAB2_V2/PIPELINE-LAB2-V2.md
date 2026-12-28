# Lab 2 V2 · Từ một ảnh đến mô hình phân loại mèo và chó

Tài liệu này hướng dẫn tự viết [Lab_2_V2.ipynb](Lab_2_V2.ipynb). Bắt đầu bằng ô đọc dữ liệu đang có. Chạy từng ô, xem đầu ra và viết một câu nhận xét trước khi đi tiếp. Các số liệu EDA bên dưới dùng để đối chiếu. Phần huấn luyện là kế hoạch cho V2.

## 1. Problem Definition · Người dùng cần gì?

Một người muốn gắn nhãn ảnh thú cưng trong album. Đây là tình huống minh họa cho bài toán thị giác máy tính có giám sát, nghĩa là mỗi ảnh học đi kèm đáp án đúng.

| Câu hỏi nghiệp vụ | Cách chuyển thành yêu cầu kỹ thuật |
|---|---|
| Người dùng đưa gì vào? | Một ảnh đọc được, có thể nhận ra mèo hoặc chó. Nhiều con cùng loài vẫn có một nhãn. |
| Người dùng nhận gì? | Tên loài và điểm dự đoán của ảnh. Nếu tệp hỏng, báo lỗi đọc ảnh. |
| Thế nào là dự đoán tốt? | Đúng trên ảnh mới, theo dõi riêng số mèo bị đoán thành chó và ngược lại. Đề chưa đặt ngưỡng nghiệm thu. |
| Trường hợp nào cần người xem lại? | Ảnh có cả hai loài, ảnh không có thú cưng hoặc không thể xác định loài. Mạng hai lớp vẫn có thể cho điểm cao ở những ảnh này. |
| Mô hình nào đáng dùng? | So độ chính xác trên validation, thời gian dự đoán một ảnh và dung lượng lưu trên cùng thiết bị. |

**Hai nhánh gặp nhau khi huấn luyện.** Nhánh dữ liệu tạo các lô ảnh và nhãn. Nhánh mô hình tạo mạng có hai đầu ra. Sau khi đánh giá, lỗi có thể dẫn về cả hai nhánh, chẳng hạn sửa cách cắt ảnh hoặc mở thêm lớp để học.

## 2. Data Collection · Ảnh đến từ đâu?

**Mục đích** là tạo được bộ ảnh có nguồn gốc, nhãn và vai trò rõ ràng. Chỉ mở trang xem trước sẽ thấy một phần dữ liệu.

1. Đọc [thẻ dữ liệu Bingsu/Cat_and_Dog](https://huggingface.co/datasets/Bingsu/Cat_and_Dog). Tác giả mô tả nguồn Kaggle và đã lọc trùng. Ghi phiên bản đã kiểm tra là `77396f1031920d1c116ec6d63ac397ff6aa492d3`.
2. Trong ô đầu, dùng Hugging Face Datasets lấy dữ liệu vào `ds`. In tên tập, số hàng, tên trường và thứ tự nhãn. Chọn một mẫu mỗi lớp để đối chiếu nhãn với ảnh.
3. Tách riêng test gốc. Dùng nguồn train để khảo sát và phát triển mô hình. Thu ảnh ngoài nguồn qua [bing_image_downloader](https://github.com/gurugaurav/bing_image_downloader) cho mục tiêu kiểm tra ảnh web.
4. Lập danh sách truy vấn đối xứng cho hai loài ở các bối cảnh như trong nhà, ngoài trời, thiếu sáng. Ghi ngày, truy vấn, URL nếu có, mã ảnh và tình trạng tải.
5. Rà ảnh trước khi xem dự đoán. Gán nhãn bằng mắt, ghi lý do loại ảnh hỏng, trùng, tranh, meme hoặc ngoài phạm vi. Giữ ảnh khó nếu vẫn nhận ra loài. Đối chiếu ảnh giống hệt và rà thủ công ảnh nghi gần trùng với nguồn học.
6. Khóa danh sách test Bing đã duyệt. Báo số ảnh từng lớp và số bị loại. [Lần thử trước](../LAB2/README_LAB2.md) loại cả 36 tệp. V2 cần thu đợt mới để có điểm Bing.

**Từ điển dữ liệu** — `image` là ảnh, `labels` là đáp án số, 0 là mèo và 1 là chó. Khi lưu kết quả, thêm nguồn, tập và chỉ số gốc. Ví dụ `train/15` và `test/15` là hai bản ghi riêng. Chỉ số ảnh giúp truy lại mẫu, không dùng làm đặc trưng dự đoán.

## 3. Data Preparation · EDA hỏi gì và trả lời ra sao?

EDA là khám phá dữ liệu trước khi chọn cách xử lý. Với mỗi câu, ghi **câu hỏi → phép kiểm tra → kết quả → quyết định** ngay dưới ô tương ứng.

Các thống kê gốc dưới đây được đọc lại từ dữ liệu lưu trên máy. Dòng về ảnh trùng và ví dụ ảnh khó dùng hồ sơ [Lab 2 trước](../LAB2/README_LAB2.md) cùng phiên bản.

| Câu hỏi | Cách kiểm tra và câu trả lời | Quyết định cho notebook |
|---|---|---|
| Có bao nhiêu ảnh? | Đếm hàng. Train gốc 8.000, test gốc 2.000. Chưa có validation riêng. | Tách validation từ train. |
| Có lệch lớp không? | Đếm nhãn. Train có 4.000 mèo và 4.000 chó. Test có 1.000 mỗi lớp. | Vẽ biểu đồ cột. Chưa cần tăng số mẫu riêng cho lớp nào. |
| Mô hình đoán một nhãn mãi được bao nhiêu? | Trên test gốc cân bằng, đoán tất cả là mèo đúng 1.000/2.000 = 50%. | Dùng 50% làm mốc so sánh cho tập cân bằng. Xem thêm recall từng lớp. |
| Có thiếu ảnh hoặc nhãn không? | Hai tập đều có 0 ô ảnh rỗng. Số nhãn 0 và 1 cộng lại bằng số hàng của từng tập. | Thử giải mã đầy đủ từng ảnh vì một ô có dữ liệu vẫn có thể chứa tệp hỏng. |
| Ảnh có bao nhiêu kênh? | Đọc chế độ màu. Cả 8.000 ảnh train gốc đều là RGB. | Chuẩn hóa đầu vào ảnh mới về RGB để nhận đủ ba kênh. |
| Kích thước có đồng đều không? | Rộng 57–1.050 px, trung vị 445. Cao 41–768 px, trung vị 374. Trung vị là giá trị ở giữa sau khi sắp xếp. | Vẽ phân bố rộng và cao. Đưa ảnh về cùng kích thước trước khi ghép lô. |
| Có ảnh phải phóng to nhiều không? | 936/8.000 ảnh có cạnh ngắn dưới 224 px, tức 11,7%. | Xem ảnh nhỏ trước và sau resize. Phóng to có thể làm lộ mờ, khó thấy mắt hoặc tai. |
| Cắt giữa có rủi ro gì? | 75 ảnh có cạnh dài lớn hơn hai lần cạnh ngắn. | Đặt ảnh gốc cạnh ảnh sau crop để kiểm tra con vật ở mép có bị cắt mất. |
| Có ảnh trùng sau khi nguồn đã lọc không? | Nhật ký cũ phát hiện một bản trùng pixel ở train ID 6315. Giữ một bản còn 7.999 ảnh. | Kiểm tra lại bằng nội dung RGB và kích thước. Tránh chia các bản sao sang hai tập. |
| Ảnh khó trông như thế nào? | Trong 24 ảnh mẫu trước đây, ID 7655 có chó sau hàng rào, 6069 thiếu sáng, 3033 có mèo ở góc tối. | Mở 12 ảnh ngẫu nhiên mỗi lớp với seed cố định. Dùng các tình huống này làm nhóm kiểm tra lỗi. |
| Có bao nhiêu nhãn sai? | Chưa biết. Xem 24 ảnh chỉ cho bằng chứng trên mẫu đã xem. | Ghi ID nghi sai, nhãn cũ, nhãn xác nhận và lý do. Tránh suy rộng cho toàn bộ tập. |

**Ví dụ viết nhận xét** — “Có 75 ảnh rất dài hoặc rất rộng. Mình sẽ xem ảnh trước và sau cắt giữa. Nếu phần đầu con vật bị mất thường xuyên, mình sẽ thử giữ tỉ lệ và thêm viền rồi so trên validation.” Đây là giả thuyết cần kiểm tra.

## 4. Làm sạch và chia tập · Ảnh nào được dùng ở đâu?

1. Kiểm tra đọc ảnh, nhãn và trùng pixel. Nếu hai bản trùng có nhãn khác nhau, đưa vào danh sách rà bằng mắt. Với ảnh gần giống hoặc cùng một cảnh, gom nhóm trước khi chia để tránh rò rỉ dữ liệu.
2. Chỉ sửa nhãn train khi có bằng chứng. Với test HF, chỉ loại ảnh hỏng có ghi nhận. Nếu phát hiện trùng giữa train và test, gỡ bản tương ứng bên train rồi chia lại trước khi học.
3. Chia train gốc đã làm sạch theo tỉ lệ 80/20 với seed 42. Phân tầng nghĩa là duy trì gần cùng tỉ lệ mèo/chó ở hai tập. Lưu danh sách ID để mọi mô hình dùng cùng mẫu.
4. Nếu chỉ loại một bản trùng và chia theo từng ảnh như lần trước, 7.999 ảnh sẽ cho **6.399 train và 1.600 validation**. Chia theo nhóm có thể làm số thực khác. In lại số từng lớp và kiểm tra nhóm không giao nhau.

| Tập | Câu hỏi được phép trả lời |
|---|---|
| Train | Cập nhật trọng số thế nào để giảm lỗi? |
| Validation | Epoch nào, mô hình nào và cấu hình nào tốt hơn? |
| Test HF | Mô hình đã chọn làm tốt trên ảnh mới cùng nguồn đến đâu? |
| Test Bing | Mô hình đã chọn làm tốt trên mẫu ảnh web đã duyệt đến đâu? |

## 5. Processing và Feature Engineering · Ảnh trở thành số thế nào?

- **Processing** là chuẩn bị đầu vào. Dùng `torchvision.transforms` theo cấu hình trọng số. Với train, cắt nhẹ ngẫu nhiên về 224×224, lật ngang và xoay nhẹ. Với validation, test và demo, resize giữ tỉ lệ rồi cắt giữa cố định.
- Chuyển ảnh RGB thành tensor, tức mảng số có dạng [3, 224, 224]. Đưa giá trị pixel về [0, 1], sau đó chuẩn hóa từng kênh theo ImageNet bằng công thức (giá trị − trung bình) / độ lệch chuẩn.
- **Feature Engineering** là tạo cách biểu diễn hữu ích cho dự đoán. Ở đây mạng pretrained học sẵn cách kết hợp cạnh, hoa văn và hình dáng. ResNet18 tạo 512 số mô tả mỗi ảnh cho lớp phân loại mới.
- **Dataset** trả một cặp ảnh và nhãn. **DataLoader** gom nhiều cặp. Ví dụ lô 32 ảnh có hình dạng [32, 3, 224, 224] và 32 nhãn nguyên. Chỉ xáo trộn train.
- **Kiểm tra** cùng một ảnh validation chạy hai lần cho cùng tensor. Hiển thị ảnh train đã biến đổi sau khi đảo chuẩn hóa để kiểm tra màu và vùng cắt.

## 6. Model Building · Vì sao bắt đầu từ ResNet18?

Transfer learning tận dụng đặc trưng đã học trên ImageNet. Bắt đầu với ResNet18 để thực hành trên CPU, sau đó dùng cùng quy trình cho VGG16 và DenseNet121. Dùng `torchvision.models` để khảo sát theo đề, `timm` để nạp checkpoint ImageNet thuộc họ `tv_in1k`. Ghi tên bộ trọng số thật sự dùng cho từng lần chạy.

| Thành phần | Việc cần làm | Tự kiểm tra |
|---|---|---|
| Kiến trúc gốc | In cấu trúc, lớp cuối và tổng tham số. | ResNet18 đưa 512 đặc trưng vào lớp 1.000 đầu ra. |
| `_mymodel` | Kế thừa `torch.nn.Module`. Trong `__init__`, tải trọng số, khóa phần cũ, thay lớp cuối. | Lớp Linear mới có 512 × 2 trọng số và 2 độ lệch, tổng 1.026 tham số học được. |
| `forward` | Nhận lô ảnh, trả hai điểm thô (logits) cho mỗi ảnh. | Đầu vào 32 ảnh cho đầu ra [32, 2]. Ví dụ [0,2 và 1,7] thì chọn chó vì điểm thứ hai cao hơn. |
| Freeze | Khóa gradient và đặt phần đã khóa ở eval để BatchNorm giữ thống kê. | Trước khi thử ảnh giả, bật eval. So trọng số và thống kê BatchNorm trước/sau một bước học. |
| Fine-tune | Cho phép cập nhật thêm khối cuối layer4 của ResNet18. | Đếm lại số tham số học. Con số 1.026 chỉ áp dụng cho ResNet18 khi chỉ học lớp cuối. |

## 7. Model Training · Mô hình học khi nào?

**Baseline** là cấu hình mốc. Dùng ResNet18 khóa phần rút đặc trưng, CrossEntropyLoss, Adam, learning rate 0,001, batch 32 và 5 epoch. Một epoch là một lượt qua tập train. Với 6.399 ảnh và giữ lô cuối, có 200 bước cập nhật mỗi epoch.

1. Xóa gradient cũ để tránh cộng dồn ngoài ý muốn. Đưa batch qua mạng để nhận logits.
2. CrossEntropyLoss so logits với nhãn thật. Dùng trực tiếp điểm thô. Backward tính gradient, tức mức thay đổi của loss theo từng tham số.
3. Adam cập nhật tham số được mở. Thử một batch trước, kiểm tra loss hữu hạn, lớp cuối thay đổi và phần khóa đứng yên.
4. Cuối epoch, đặt eval và tắt gradient để đo validation. Tính loss trung bình có tính số ảnh từng lô. Ghi loss và accuracy của train và validation vào TensorBoard.
5. Lưu checkpoint khi accuracy validation tăng. Nếu bằng nhau, ưu tiên loss validation thấp hơn. Lưu kèm kiến trúc, tiền xử lý, nhãn, seed, ID tập, cấu hình và epoch. Mỗi lần chạy dùng thư mục riêng.

## 8. Thí nghiệm và cải thiện · Thay điều gì để trả lời câu hỏi nào?

Trước mỗi đợt, ghi dự đoán cá nhân. Sau khi chạy, ghi số đo, chênh lệch so với mốc và giải thích. Giữ chung tập, thiết bị, số epoch và điều kiện đo. Chạy thử một epoch để tìm lỗi trước khi chạy đủ.

| Đợt | Biến thay đổi | Giả thuyết để tự phản biện | Bằng chứng cần lấy |
|---|---|---|---|
| 1 | ResNet18, VGG16, DenseNet121 | VGG16 có thể tốn thời gian và dung lượng hơn. Điểm có tăng đủ để đáng dùng? | Accuracy và loss validation, giây/epoch, MB lưu, độ trễ một ảnh sau khi làm nóng máy. |
| 2 | LR 0,01 / 0,001 / 0,0001 | Bước lớn có thể học nhanh nhưng dao động. | Cùng ResNet18, batch 32. So đường loss qua nhiều epoch. |
| 3 | Batch 16 / 32 / 64 | Lô lớn có thể tăng tốc độ xử lý nhưng giảm số lần cập nhật. | Cùng ResNet18, LR 0,001. Ghi ảnh/giây và số bước mỗi epoch. |
| 4 | Khóa hoặc mở layer4 | Học thêm đặc trưng có thể giúp nhận ảnh khác ImageNet. | Cùng ResNet18 và LR 0,0001. So điểm validation, số tham số học, thời gian. |

Bốn đợt cần 8 cấu hình riêng khi dùng lại các mốc trùng nhau. Nếu train loss giảm còn validation loss tăng nhiều epoch, xem xét quá khớp. Nếu loss nhảy mạnh, rà LR, lô ảnh và nhãn trước khi kết luận nguyên nhân.

## 9. Evaluation và Error Analysis · Sai ở đâu, vì sao?

- Xếp hạng theo validation rồi khóa checkpoint. Nếu điểm và loss cùng bằng nhau, ưu tiên độ trễ thấp hơn. Chấm HF và Bing riêng. Ghi số ảnh, checkpoint và điều kiện chạy mỗi tập.
- Accuracy = số đúng / tổng ảnh. Ma trận nhầm lẫn đặt nhãn thật theo hàng, dự đoán theo cột. Recall mèo = số mèo đoán đúng / tổng mèo thật.
- Ví dụ minh họa cách tính, chưa phải số đo V2. Nếu 10 mèo có 8 đúng, 10 chó có 9 đúng, accuracy là 17/20 = 85%. Recall mèo là 80%, recall chó là 90%.
- Xem cả ảnh đúng và sai, ghi ID, nhãn thật và nhãn đoán. Nếu thấy nhiều ảnh tối bị sai, tính số sai trên toàn bộ ảnh tối rồi so nhóm đủ sáng. Chỉ xem ảnh sai sẽ thiếu mẫu số.
- Để thử giả thuyết cắt mất tai, so ảnh gốc với ảnh sau crop rồi thử cách resize khác trên validation. Nếu đã dùng lỗi test để chỉnh mô hình, cần tập độc lập mới cho vòng đánh giá sau.

## 10. Deployment → Inference → Demo → Monitoring

| Bước | Việc làm và đầu ra cần xem |
|---|---|
| Deployment · Đưa vào sử dụng | Lưu model, nhãn và transform. Khởi động lại kernel, tải checkpoint và so điểm trên cùng ảnh với trước khi lưu. Demo Jupyter đáp ứng phạm vi lab. |
| Inference · Suy luận | Mở ảnh → kiểm tra đọc được → RGB → transform cố định → thêm chiều batch → eval → hai logits → chọn nhãn. Softmax cho điểm của ảnh cụ thể. |
| Demo | Thử ảnh mèo, ảnh chó, ảnh hỏng và ảnh ngoài phạm vi. Ghi cách trả lỗi và trường hợp mạng vẫn đoán dù ảnh thiếu thú cưng. |
| Monitoring · Theo dõi | Khi học, xem bốn đường loss/accuracy. Khi dự đoán, theo dõi số ảnh, tỉ lệ tệp lỗi, độ trễ và tỉ lệ nhãn theo đợt. Muốn đo accuracy cần nhãn được xác nhận. |
| Improve · Cải thiện | Nếu lỗi tập trung ở ảnh tối, kiểm tra nguồn ảnh, bổ sung ảnh tối vào train và đo lại trên validation. Nếu ảnh ngoài phạm vi xuất hiện nhiều, cân nhắc lớp “khác” với dữ liệu được gán nhãn. |

## 11. Cách chia notebook để tự code từ số 0

Mỗi chức năng có ba ô liền nhau. Ô Markdown đầu ghi câu hỏi, đầu vào và dự đoán. Ô code chỉ làm một việc. Ô Markdown sau giải thích từng dòng, ghi kết quả thực và chỉ ra biến nào chuyển sang ô kế tiếp. Dùng tên có nghĩa, ví dụ `train_labels` thay cho tên một chữ.

| Nhóm ô | Thứ tự chức năng, mỗi mũi tên sang một ô mới | Kết quả chuyển tiếp |
|---|---|---|
| Nguồn ảnh | Đọc dữ liệu → in schema → xem một ảnh → đếm nhãn | `ds`, ảnh mẫu và nhãn |
| EDA | Khảo sát kích thước → kiểm tra lỗi → rà trùng → xem ảnh khó | Bảng thống kê, ID hợp lệ, nhật ký loại |
| Chuẩn bị | Chia tập → xem trọng số → tạo transforms → định nghĩa Dataset → tạo DataLoader | Ba loader và một lô đã kiểm tra |
| Mô hình | In kiến trúc → định nghĩa lớp → thử forward → kiểm tra freeze | Mạng trả hai điểm cho mỗi ảnh |
| Học | Viết một bước cập nhật → một epoch → validation → lưu model → so thí nghiệm | Bảng validation và checkpoint |
| Chấm và dùng thử | Tải lại → chấm test → vẽ ma trận → xem lỗi → dự đoán ảnh mới → ghi nhận xét | Kết luận có số liệu và ví dụ |

**Mẫu note sau ô đếm nhãn** — “Dòng 1 lấy cột labels của train từ ds. Dòng 2 đếm số lần xuất hiện từng mã. Dòng 3 in kết quả. Có 4.000 ảnh mỗi lớp. Ô chia tập sẽ dùng lại cột nhãn để giữ tỉ lệ này.”

## 12. Phản biện và quyết định trước khi triển khai

1. **Hai yêu cầu test có vai trò khác nhau.** Đề ghi 2.000 ảnh HF và muốn test Bing. Đề xuất giữ HF làm mốc cùng nguồn, Bing là đánh giá chính cho ảnh web. Nếu thiếu ảnh Bing hợp lệ, công bố phần còn thiếu.
2. **“Đã lọc trùng” vẫn cần kiểm chứng.** Mẫu 6315 cho thấy kiểm tra theo pixel có ích. Dấu vân tay ảnh chỉ giúp tìm ứng viên. Cần rà bằng mắt trước khi loại ảnh gần giống.
3. **“Mô hình hiệu quả nhất” phụ thuộc mục tiêu.** Với lab, ưu tiên accuracy validation và báo chi phí kèm theo. Nếu mục tiêu là demo trên laptop, cần chốt giới hạn độ trễ trước khi dùng tốc độ làm tiêu chí chính.
4. **Thứ tự xử lý phải ngăn rò rỉ.** Khảo sát và lọc trùng trước khi chia. Chỉ tăng cường ảnh train sau khi chia. Áp dụng biến đổi hình học trước bước chuẩn hóa để dễ kiểm tra kết quả.
5. **Cách bàn giao.** Dùng [bản tự gõ](Lab_2_V2.ipynb) trước rồi mở [bản lời giải](Lab_2_V2_Loi_Giai.ipynb) ở đúng số bài. Hai bản cùng trình tự. Phần B giải thích pretrained, kiểm tra 512 đặc trưng và 1.026 tham số.

Khi kết luận, ghi mô hình thắng trên validation, điểm test theo từng nguồn, chi phí và một nhóm lỗi có bằng chứng. Giữ các suy đoán về nguyên nhân ở dạng giả thuyết đến khi kiểm tra được. Đối chiếu [tiêu chí Lab 2 trong AGENTS.md](../AGENTS.md) trước khi nộp.
