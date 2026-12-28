# Quy tắc làm việc cho dự án Deep Learning

Bộ quy tắc này áp dụng cho toàn bộ **LAB 1, LAB 2 và LAB 3**, xuyên suốt từ đọc đề đến bàn giao dự án. Mục 1–14 là quy tắc chung; các mục 14.1–14.3 quy định tiêu chí riêng cho từng lab. Với từng lab, chọn các phần phù hợp; các kỹ thuật được nhắc đến không đồng nghĩa phải triển khai tất cả.

## 1. Mục tiêu và phạm vi

Dự án phải có quy trình rõ ràng:

**Xác định yêu cầu → thu thập dữ liệu → khảo sát và chuẩn bị dữ liệu → xây dựng mô hình → huấn luyện → đánh giá → phân tích lỗi → sử dụng thử → bàn giao.**

Mọi phần triển khai phải phục vụ yêu cầu của đề hoặc một mục tiêu đã thống nhất.

Phân biệt ba mức yêu cầu:

- **Bắt buộc theo đề:** phải hoàn thành và có bằng chứng.
- **Quy chuẩn dự án:** các yêu cầu về chất lượng, khả năng chạy lại và cách tổ chức công việc trong bộ rule này.
- **Mở rộng:** thực hiện khi có giá trị và phù hợp tài nguyên; không tự biến thành điều kiện hoàn thành lab.

## 2. Xác định yêu cầu trước khi triển khai

Trước khi viết phần xử lý chính, cần ghi rõ:

| Nội dung | Cần xác định |
|---|---|
| Bài toán | Mô hình cần giải quyết vấn đề gì? |
| Đầu vào | Kiểu dữ liệu, định dạng, ngôn ngữ hoặc kích thước |
| Đầu ra | Nhãn, điểm dự đoán hoặc kết quả mong muốn |
| Dữ liệu | Nguồn, số lượng, các trường dữ liệu và ý nghĩa nhãn |
| Đánh giá | Metric và cách chọn mô hình |
| Giới hạn | CPU/GPU, bộ nhớ, thời gian và dung lượng |
| Bàn giao | Code, notebook, báo cáo, biểu đồ, mô hình hoặc demo |

Lập checklist liên kết **từng yêu cầu của đề với phần triển khai và kết quả chứng minh**.

Không tự đặt ngưỡng accuracy hoặc thời hạn rồi coi đó là yêu cầu của giảng viên. Những giả định ảnh hưởng đến kết quả phải được ghi rõ.

## 3. Quản lý và khảo sát dữ liệu

Trước khi huấn luyện, phải:

- Ghi nguồn dữ liệu, phiên bản hoặc thời điểm lấy dữ liệu.
- Xác định schema và cách ánh xạ nhãn.
- Kiểm tra dữ liệu rỗng, sai định dạng và trùng lặp.
- Khảo sát số lượng mẫu, phân bố lớp và những đặc điểm quan trọng.
- Hiển thị một số mẫu thực tế để xác nhận dữ liệu được hiểu đúng.

EDA phải trả lời được các câu hỏi liên quan đến bài toán. Ví dụ:

- Dữ liệu văn bản: độ dài câu, ngôn ngữ, tỷ lệ hai lớp.
- Dữ liệu ảnh: kích thước, số kênh, phân bố lớp, ảnh bất thường.

Mọi quyết định loại bỏ hoặc chỉnh sửa dữ liệu cần có lý do và ghi nhận số lượng mẫu bị ảnh hưởng.

## 4. Chia dữ liệu và phòng tránh rò rỉ

Với bài có huấn luyện và chọn cấu hình, chuẩn bị các tập với vai trò riêng:

- **Train:** học và cập nhật trọng số.
- **Validation:** theo dõi quá trình học, chọn cấu hình và checkpoint.
- **Test:** đánh giá cuối sau khi lựa chọn đã hoàn tất.

Ưu tiên sử dụng cách chia chuẩn của bộ dữ liệu nếu phù hợp. Không để mẫu trùng hoặc những nhóm dữ liệu có quan hệ chặt chẽ rơi vào nhiều tập khi điều đó gây rò rỉ.

Các bước tiền xử lý cần học thống kê từ dữ liệu, như chuẩn hóa hoặc xây dựng bộ mã hóa, phải được fit trên train rồi áp dụng sang validation/test.

Không dùng test để chọn learning rate, số epoch hoặc cấu hình mô hình.

## 5. Tiền xử lý và biểu diễn đầu vào

Tiền xử lý phải phù hợp với loại dữ liệu và mô hình:

- **Ảnh:** biến đổi kích thước, chuyển tensor, chuẩn hóa và augmentation khi phù hợp.
- **Văn bản:** tokenizer tương ứng với mô hình, giới hạn độ dài, padding và các trường đầu vào cần thiết.
- **Dữ liệu có cấu trúc:** xử lý giá trị thiếu, mã hóa và chuẩn hóa khi cần.

Phải giải thích được mỗi bước phục vụ mục đích gì.

Quy tắc xử lý đầu vào khi đánh giá và dự đoán thực tế phải tương thích với khi huấn luyện. Augmentation ngẫu nhiên dành cho train không được tự động áp dụng vào đánh giá.

Feature engineering là lựa chọn theo bài toán, không phải bước bắt buộc trong mọi mô hình Deep Learning.

## 6. Lựa chọn và giải thích mô hình

Chọn mô hình dựa trên dữ liệu, yêu cầu đề và tài nguyên.

Phân biệt:

- **Train from scratch:** khởi tạo mô hình và học từ đầu.
- **Sử dụng mô hình có sẵn:** dự đoán bằng trọng số đã được huấn luyện.
- **Transfer learning/fine-tuning:** tận dụng trọng số có sẵn để học tác vụ hoặc dữ liệu mục tiêu.

Nếu áp dụng cách nhìn backbone và head, cần giải thích:

- **Backbone:** tạo biểu diễn hoặc đặc trưng từ đầu vào.
- **Head:** chuyển biểu diễn thành đầu ra của tác vụ.

Không ép mọi kiến trúc phải có cấu trúc backbone/head tách biệt giống nhau.

Với mô hình tự xây dựng bằng PyTorch, sử dụng lớp kế thừa `nn.Module` và tổ chức `__init__()`/`forward()` phù hợp. Với Hugging Face, có thể dùng lớp mô hình và `Trainer` do thư viện cung cấp.

## 7. Chọn chiến lược huấn luyện

Ghi rõ phần tham số nào được cập nhật:

- Đóng băng backbone và chỉ huấn luyện head.
- Mở một phần backbone để fine-tune.
- Fine-tune toàn bộ mô hình.
- Dùng kỹ thuật thích nghi tham số như LoRA/QLoRA khi có lý do phù hợp.

Các lựa chọn trên **không phải danh sách bắt buộc phải làm hết**. LoRA/QLoRA là phần mở rộng nếu đề, mô hình hoặc giới hạn tài nguyên cần đến.

Trước mỗi lần chạy, lưu cấu hình tối thiểu:

- Tên mô hình/checkpoint.
- Dữ liệu và cách chia.
- Seed.
- Batch size và số epoch.
- Learning rate, optimizer và loss.
- Lịch đánh giá, lưu checkpoint và tiêu chí chọn mô hình.

## 8. Kiểm tra trước và theo dõi khi huấn luyện

Chạy thử với ít dữ liệu trước khi chạy đầy đủ. Xác nhận:

- Batch có đúng cấu trúc và kiểu dữ liệu.
- Đầu ra tương ứng với số lớp.
- Loss có giá trị hữu hạn.
- Những tham số dự kiến học thực sự được cập nhật.
- Bước đánh giá và lưu checkpoint hoạt động.
- Bộ nhớ đáp ứng cấu hình chạy.

Luồng học cần được hiểu đúng:

**Forward → tính loss → backward tính gradient → optimizer cập nhật trọng số.**

Trong quá trình chạy, ghi nhận loss, metric validation và cấu hình thực nghiệm. Nếu điều chỉnh cấu hình, phải ghi lại thay đổi để so sánh được các lần chạy.

Không tuyên bố đã huấn luyện thành công khi mới chỉ viết code hoặc chạy kiểm tra ngắn.

## 9. Đánh giá và phân tích lỗi

Chọn metric phù hợp với bài toán. Với phân loại, có thể sử dụng accuracy, precision, recall, F1 và confusion matrix theo nhu cầu.

Báo cáo phải chỉ rõ:

- Kết quả được đo trên tập nào, bao nhiêu mẫu.
- Checkpoint nào được đánh giá.
- Điều kiện hoặc giới hạn của lần chạy.
- Khác biệt giữa các cấu hình nếu có thử nghiệm.

Thực hiện phân tích các mẫu sai để tìm nguyên nhân có thể có: nhãn sai, dữ liệu khó, mất cân bằng lớp, cắt mất nội dung hoặc khác biệt miền dữ liệu.

Phải phân biệt **nguyên nhân đã kiểm chứng** với **giả thuyết cần kiểm tra**. Không sửa nhãn hoặc loại mẫu chỉ để tăng điểm.

Điểm tin cậy của một dự đoán không được trình bày như accuracy của toàn mô hình.

## 10. Inference, demo và monitoring

Demo cần thể hiện được luồng:

**Nhận đầu vào → kiểm tra đầu vào → tiền xử lý → dự đoán → diễn giải đầu ra.**

Với mô hình đã fine-tune, cần lưu các thành phần cần thiết để tải lại: trọng số, tokenizer hoặc bộ tiền xử lý, cấu hình và ánh xạ nhãn.

Kiểm tra demo bằng dữ liệu mới và một số đầu vào không hợp lệ.

Phân biệt hai loại theo dõi:

- **Khi huấn luyện:** loss, metric và diễn biến giữa các epoch.
- **Khi inference:** thống kê đầu vào, đầu ra, lỗi và thời gian xử lý khi có nhu cầu.

Trong phạm vi lab, demo local hoặc notebook có thể đáp ứng bước sử dụng thử. Dashboard vận hành, giám sát liên tục và triển khai production là phần mở rộng nếu được yêu cầu.

## 11. Kiểm thử, CI/CD và quản lý repository

Kiểm thử tập trung vào những lỗi có ảnh hưởng thực tế:

- Schema và ánh xạ nhãn.
- Tiền xử lý và cấu trúc batch.
- Khả năng forward với dữ liệu mẫu.
- Tính đúng của metric trên ví dụ nhỏ biết trước kết quả.
- Lưu/tải mô hình và đường đi inference.

Nếu thiết lập CI, ưu tiên các kiểm tra nhẹ. Không mặc định tải toàn bộ dataset hoặc huấn luyện đầy đủ mỗi lần push.

CD, tự động triển khai hoặc xuất bản mô hình chỉ bổ sung khi thuộc phạm vi đã thống nhất.

Repository cần có hướng dẫn chạy và quy tắc bỏ qua file phù hợp. Không commit API key, dữ liệu nhạy cảm, cache hoặc checkpoint lớn ngoài chủ đích.

## 12. Khả năng tái hiện và tài liệu bàn giao

Người khác phải hiểu cách chạy dự án từ tài liệu được cung cấp.

Tối thiểu cần ghi:

- Môi trường và dependencies.
- Cách lấy dữ liệu.
- Thứ tự chạy.
- Cấu hình thực nghiệm.
- Vị trí kết quả và mô hình.
- Kết quả đã đo cùng giới hạn hiện có.

Notebook phải chạy được theo thứ tự từ đầu xuống cuối, tránh phụ thuộc vào biến còn sót từ phiên làm việc trước.

Không ghi kết quả dự kiến thành kết quả thực nghiệm.

## 13. Quy tắc phối hợp giữa người dùng và AI

Trong quá trình làm việc, AI phải:

- Đọc đề, rule và cấu trúc hiện có trước khi thay đổi.
- Duy trì checklist yêu cầu và bằng chứng hoàn thành.
- Tiến hành các công việc đã được giao; hỏi khi thiếu thông tin có thể làm thay đổi đáng kể phạm vi hoặc kết quả.
- Giải thích các quyết định quan trọng về dữ liệu, mô hình và đánh giá.
- Kiểm tra phù hợp với thay đổi và tài nguyên.
- Báo rõ phần đã viết, đã chạy, đã xác minh và còn bị chặn.
- Cập nhật tài liệu khi thay đổi làm ảnh hưởng cách chạy hoặc cách hiểu kết quả.

Khi phát hiện yêu cầu chưa đáp ứng, cần xử lý hoặc ghi rõ giới hạn. Không đánh dấu hoàn thành chỉ vì code chạy không báo lỗi.

## 14. Điều kiện hoàn thành dự án

Một lab được coi là hoàn thành khi:

- Các yêu cầu bắt buộc trong đề đã có kết quả chứng minh.
- Luồng xử lý chạy được theo hướng dẫn.
- Dữ liệu và cách chia được mô tả rõ.
- Huấn luyện/đánh giá được thực hiện đúng vai trò các tập.
- Kết quả được ghi trung thực và có nhận xét.
- Các file cần bàn giao đã được tổ chức đầy đủ.
- Những phần chưa chạy hoặc còn giới hạn được công bố rõ.

Các tiêu chí dưới đây dựa trên đề thực hành đã được cung cấp. Quy chuẩn dự án bổ sung phải được phân biệt với yêu cầu của đề. Không tự áp đặt ngưỡng accuracy, số epoch hoặc số lần thử nghiệm khi đề chưa quy định; ghi rõ lựa chọn và lý do trong kế hoạch thực hiện.

### 14.1. LAB 1 — PyTorch FashionMNIST Classification

**Mục tiêu:** nắm được quy trình học sâu cơ bản và tự xây dựng, huấn luyện, đánh giá một mạng phân loại FashionMNIST bằng PyTorch.

**Yêu cầu theo đề và bằng chứng hoàn thành:**

| Hạng mục | Tiêu chí cần thể hiện | Bằng chứng |
|---|---|---|
| Kiến thức nền | Giải thích vai trò của tensor, Dataset/DataLoader, transforms, xây dựng mô hình, autograd, tối ưu hóa và lưu/tải mô hình trong bài | Chú thích code hoặc phần giải thích trong notebook/báo cáo |
| Dữ liệu | Nạp đúng FashionMNIST, áp dụng transforms và dùng DataLoader để tạo batch | Thông tin tập dữ liệu, nhãn, kích thước đầu vào và một batch mẫu |
| Mô hình | Tự định nghĩa mạng bằng PyTorch, có đầu ra phù hợp với 10 lớp | Định nghĩa mô hình, kiến trúc và kiểm tra kích thước đầu ra |
| Huấn luyện | Tự viết training loop gồm xóa gradient cũ, forward, tính loss, backward và cập nhật trọng số | Code vòng lặp và log của lần huấn luyện thực tế |
| Đánh giá | Đo accuracy trên dữ liệu kiểm tra, đặt chế độ đánh giá và không tính gradient khi đánh giá | Accuracy, số mẫu đánh giá và mô tả cách tính |
| Thử nghiệm | Thay đổi kiến trúc hoặc siêu tham số; ghi cấu hình, kết quả và nhận xét so sánh | Bảng kết quả của các cấu hình đã chạy |
| Trực quan hóa | Vẽ loss theo quá trình huấn luyện; hiển thị ảnh cùng nhãn dự đoán và nhãn thật | Đồ thị loss và ảnh minh họa kết quả |
| Lưu/tải | Lưu mô hình, tải lại và sử dụng mô hình đã tải để dự đoán | Code lưu/tải và đầu ra kiểm tra sau khi tải |
| Bàn giao | Có mã Python, báo cáo ngắn, đồ thị loss và ảnh minh họa theo đề | Các file hoặc phần nội dung tương ứng trong notebook/báo cáo |
| Tài liệu tham khảo | Sử dụng tài liệu/tutorial PyTorch để hỗ trợ triển khai và giải thích | Ghi nguồn tham khảo đã sử dụng |

**Quy chuẩn dự án bổ sung:**

- Khi thử nghiệm và chọn cấu hình, lấy validation từ tập train; giữ riêng tập test chuẩn để đánh giá cuối. Không chọn cấu hình bằng kết quả test.
- Các cấu hình so sánh phải dùng cách chia dữ liệu và quy trình đánh giá thống nhất; ghi lại cấu hình và seed.
- Đồ thị phải ghi rõ loại loss, trục và đơn vị bước/epoch; nếu vẽ validation loss, phân biệt với train loss.
- Kiểm tra mô hình tải lại cho kết quả tương đương trước khi lưu trên cùng đầu vào ở chế độ đánh giá, trong sai số số học phù hợp.
- Phân tích một số dự đoán sai và cung cấp hướng dẫn chạy lại.

**Mở rộng:** confusion matrix, biểu đồ accuracy, phân tích theo lớp hoặc so sánh MLP/CNN khi có giá trị. Đề không bắt buộc một kiến trúc cụ thể hoặc yêu cầu thử tất cả các kiến trúc.

### 14.2. LAB 2 — Pre-trained Neural Network Architectures

**Mục tiêu:** biết khảo sát, điều chỉnh và huấn luyện các mô hình ảnh pretrained từ `torchvision.models` cho một tác vụ cụ thể, đồng thời theo dõi quá trình học bằng TensorBoard.

**Yêu cầu theo đề và bằng chứng hoàn thành:**

| Hạng mục | Tiêu chí cần thể hiện | Bằng chứng |
|---|---|---|
| Môi trường | Chuẩn bị PyTorch, torchvision và công cụ ghi/đọc log TensorBoard | Phiên bản thư viện và hướng dẫn chạy |
| Mô hình pretrained | Thử các kiến trúc pretrained khác nhau, chẳng hạn VGG, DenseNet hoặc ResNet; thực sự nạp trọng số đã học | Tên kiến trúc, bộ trọng số và kết quả từng mô hình đã chạy |
| Khảo sát kiến trúc | In cấu trúc, nhận diện các lớp, tham số và lớp phân loại cuối | Kiến trúc, vị trí thay head và thông tin tham số |
| Điều chỉnh tác vụ | Thay lớp phân loại để số đầu ra bằng số lớp dữ liệu; chọn chiến lược đóng băng hoặc mở các lớp phù hợp | Code điều chỉnh, số lớp đầu ra và danh sách/nhóm tham số được học |
| Dữ liệu | Chọn và mô tả bộ dữ liệu; dùng torchvision transforms và DataLoader | Nguồn dữ liệu, ánh xạ nhãn, transforms và batch mẫu |
| Huấn luyện | Định nghĩa loss, optimizer và training loop để học trên dữ liệu mục tiêu | Cấu hình và log huấn luyện thực tế |
| Siêu tham số | Điều chỉnh learning rate, batch size hoặc các siêu tham số phù hợp; nhận xét tác động | Bảng cấu hình, kết quả và nhận xét |
| TensorBoard | Ghi log từ lần huấn luyện thực tế và dùng TensorBoard theo dõi quá trình học | Log loss/metric, hướng dẫn mở log và ảnh hoặc kết quả quan sát |
| Đánh giá | Đánh giá mô hình trên tập test sau khi hoàn tất lựa chọn | Metric, số mẫu, checkpoint và bảng so sánh các mô hình |

**Quy chuẩn dự án bổ sung:**

- Đề chưa chỉ định bộ dữ liệu; ghi rõ lựa chọn, số lớp và lý do phù hợp với tác vụ/tài nguyên trước khi huấn luyện.
- Bảo đảm kích thước ảnh, số kênh và chuẩn hóa phù hợp với bộ trọng số của từng mô hình. Không ép mọi kiến trúc dùng cùng transforms nếu yêu cầu đầu vào khác nhau.
- Dùng cùng cách chia train/validation/test và tiêu chí đánh giá để so sánh. Nếu số mẫu, ngân sách huấn luyện hoặc điều kiện chạy khác nhau, phải công bố khác biệt.
- Ghi số tham số tổng và số tham số được huấn luyện; kiểm tra các tham số bị đóng băng không được cập nhật.
- Việc chọn một chiến lược transfer learning/fine-tuning là bắt buộc để xác định cách học; không bắt buộc triển khai toàn bộ các chiến lược đóng băng/mở lớp.
- Phân biệt log giữa các mô hình và cấu hình bằng tên lần chạy; ghi rõ bước/epoch và tập dữ liệu của từng metric.
- Dùng validation để chọn cấu hình/checkpoint. Khi đã chốt, đánh giá test và phân tích các trường hợp sai.
- Lưu/tải lại mô hình cùng cấu hình tiền xử lý và ánh xạ nhãn; kiểm tra inference bằng mô hình đã tải.
- Bàn giao code/notebook, cấu hình, bảng kết quả, log hoặc hình minh họa TensorBoard và hướng dẫn tái hiện. Đây là quy chuẩn dự án; ảnh đề LAB 2 chưa liệt kê riêng định dạng sản phẩm nộp.

**Mở rộng:** so sánh đầy đủ các chiến lược fine-tuning, đo thời gian/bộ nhớ, confusion matrix hoặc demo giao diện. Không bắt buộc dùng mọi kiến trúc ví dụ trong đề hoặc chạy mọi tổ hợp mô hình và siêu tham số.

### 14.3. LAB 3 — Get Started with Hugging Face

Áp dụng các tiêu chí đã thống nhất cho hai exercise:

| Phần | Tiêu chí cần thể hiện |
|---|---|
| Exercise 1 | Nạp mô hình sentiment, tokenize câu mẫu, dự đoán và giải thích đầu ra |
| Exercise 2 | Chuẩn bị dữ liệu hai lớp, nạp model/tokenizer, tiền xử lý, cấu hình huấn luyện, fine-tune bằng `Trainer`, đánh giá |
| Quy chuẩn dự án bổ sung | Tách validation/test đúng vai trò, phân tích lỗi, lưu/tải lại mô hình, hướng dẫn tái hiện |
| Mở rộng | So sánh nhiều mô hình, TensorBoard, LoRA/QLoRA, CI/CD hoặc triển khai dịch vụ |
