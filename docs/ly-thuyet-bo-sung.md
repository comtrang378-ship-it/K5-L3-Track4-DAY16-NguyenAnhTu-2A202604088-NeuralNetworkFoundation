# Lý thuyết bổ sung · Mạng sâu, khởi tạo và đánh giá theo lớp

Tài liệu đọc thêm cho Chặng 2b (thí nghiệm M) và phần đánh giá cuối notebook. Đọc sau khi đã chạy xong Chặng 2. Mọi con số dưới đây đo trên chính labkit này (mã `CHECK`, phiên `LAB-2026`, 1 seed). Kết quả của bạn sẽ lệch vài điểm phần trăm vì seed khác nhau.

## 1. Đạo hàm của hàm kích hoạt quyết định gradient đi được bao xa

Khi lan truyền ngược, gradient ở lớp đầu là tích của nhiều thừa số, mỗi lớp góp một thừa số dạng `W · f'(z)`. Nếu tích `W · f'(z)` của mỗi lớp nhỏ hơn 1 (nói chính xác: Jacobian từng lớp co lại), gradient co theo cấp số nhân khi mạng sâu thêm. Đạo hàm `f'` nhỏ đẩy về phía đó, còn trọng số lớn có thể bù lại, thậm chí làm gradient **nổ** (ví dụ W = 8 tại z = 0 với sigmoid cho 8 × 0,25 = 2 mỗi lớp).

| Hàm | Đạo hàm lớn nhất | Ghi chú |
|---|---|---|
| sigmoid | 0,25 (tại z = 0) | Riêng phần đạo hàm sau 6 lớp: 0,25⁶ ≈ 2,4·10⁻⁴; gradient thật còn tuỳ trọng số |
| tanh | 1 (tại z = 0) | Tâm 0, đỡ hơn sigmoid nhưng vẫn bão hoà khi \|z\| lớn |
| ReLU | 1 (z > 0), 0 (z < 0) | Không co gradient ở nửa dương; nơ-ron có thể "chết" nếu luôn nhận z < 0 |

**Đo trên labkit.** Mạng 6 lớp ẩn 256, có chuẩn hoá đầu vào, momentum 0,9, 10 epoch:

| Hàm kích hoạt | Val % | Train % | Gradient lớp đầu / lớp cuối | `diagnose` |
|---|---|---|---|---|
| sigmoid | 5,4 | 5,3 | 6,5·10⁻⁵ | không học được, gradient biến mất |
| tanh | 85,4 | 100 | 4,05 | overfit |
| relu | 79,8 | 98,5 | 1,34 | overfit |
| sigmoid, chỉ 1 lớp ẩn 256 | 91,3 | 99,3 | 1,35 | ổn |

Đọc bảng này:

- 5,4% gần bằng việc luôn đoán lớp đông nhất. Mạng sigmoid 6 lớp **không học gì cả**, dù cùng optimizer và learning rate với hai mạng còn lại.
- Cùng hàm sigmoid nhưng chỉ 1 lớp thì đạt 91%. Thủ phạm là **độ sâu nhân với đạo hàm nhỏ**, bản thân sigmoid không "hỏng".
- Trong `L.viz.gradients`, gradient của mạng sigmoid giảm dần như bậc thang từ lớp cuối về lớp đầu: khoảng 0,7 ở lớp cuối, khoảng 4·10⁻⁵ ở lớp đầu.

**Cách chữa vanishing gradient** (không cái nào bắt buộc trong lab, nêu để bạn biết hướng đi):

1. Dùng hàm kích hoạt có đạo hàm không co (ReLU và các biến thể như LeakyReLU, GELU).
2. Khởi tạo đúng thang (mục 2).
3. Chuẩn hoá bên trong mạng, ví dụ BatchNorm (Ioffe & Szegedy, 2015).
4. Thêm kết nối tắt (skip/residual) để gradient có đường đi thẳng.
5. Giới hạn hoặc chuẩn hoá độ lớn gradient. Cách này chữa gradient **nổ** nhiều hơn là gradient biến mất.

## 2. Khởi tạo: giữ phương sai không đổi qua các lớp

Ý tưởng chung là chọn phương sai của trọng số sao cho tín hiệu không phóng to hay teo nhỏ khi đi qua từng lớp.

- **Xavier/Glorot** (Glorot & Bengio, 2010): `Var(W) = 2 / (fan_in + fan_out)`. Hợp với tanh và sigmoid.
- **He/Kaiming** (He và cộng sự, 2015): `Var(W) = 2 / fan_in`. Hệ số 2 bù cho việc ReLU cắt bỏ nửa âm, khiến phương sai giảm một nửa sau mỗi lớp.

Ô cuối Chặng 2b đo độ lệch chuẩn đầu ra ngay lúc khởi tạo, với mạng 10 lớp rộng 256 (chưa huấn luyện):

| Hàm · khởi tạo | std lớp 1 | std lớp 5 | std lớp 10 |
|---|---|---|---|
| relu · mặc định của PyTorch | 0,34 | 0,025 | 0,023 |
| relu · xavier | 0,58 | 0,13 | 0,022 |
| relu · he | 0,82 | 0,73 | 0,69 |
| tanh · mặc định | 0,46 | 0,062 | 0,044 |
| tanh · xavier | 0,63 | 0,32 | 0,23 |
| tanh · he | 0,72 | 0,57 | 0,56 |

Với ReLU, chỉ khởi tạo He giữ được tín hiệu đến lớp 10. Hai cách còn lại làm nó teo hơn 10 lần. Khởi tạo mặc định của `nn.Linear` chọn thang nhỏ hơn cả hai công thức trên, nên tín hiệu teo nhanh ở mọi hàm kích hoạt.

Với tanh, He cho std lớn hơn Xavier ở bảng này. Đừng đọc đó là "He tốt hơn cho tanh": std lớn đồng nghĩa nhiều nơ-ron tanh dễ bão hoà hơn, và chỉ huấn luyện thật mới trả lời được cách nào tốt hơn.

labkit không cho đổi cách khởi tạo, nên phần này chỉ để quan sát, không tính điểm.

## 3. Nơ-ron ReLU "chết"

Một nơ-ron ReLU "chết" khi đầu vào của nó âm với mọi mẫu. Lúc đó gradient hiện tại đi qua nó bằng 0, nên tự nó không có tín hiệu để thoát ra và thường kẹt luôn. Nó chỉ có thể hồi lại nhờ yếu tố bên ngoài, ví dụ các lớp phía trước thay đổi làm đầu vào của nó đổi dấu, hoặc quán tính momentum còn dư đẩy trọng số đi tiếp. Thường gặp khi learning rate quá lớn hoặc khởi tạo xấu (Lu và cộng sự, 2019).

Chúng tôi đã thử đo trên labkit, mạng (256, 256) với lr 0,01 · 0,1 · 0,3:

| lr | Tỉ lệ nơ-ron chết | Ghi chú |
|---|---|---|
| 0,01 | 0% | — |
| 0,1 | 0–1,2% | — |
| 0,3 | khoảng 61% | Mô hình đã phân kỳ trước đó |

Vì nơ-ron chết ở lr 0,3 lẫn với chuyện phân kỳ, thí nghiệm này **không** tách được hiện tượng nơ-ron chết, nên notebook không đưa vào. Ghi lại như một kết quả âm: với mạng nông và đầu vào đã chuẩn hoá, ReLU chết hiếm khi là nút thắt.

## 4. Momentum: learning rate hiệu dụng

SGD có momentum β cộng dồn gradient cũ: `v ← β·v + g`, rồi `w ← w − lr·v`.

Khi gradient gần như không đổi qua nhiều bước, `v` tiến tới `g / (1 − β)`. Vì vậy **learning rate hiệu dụng ≈ lr / (1 − β)**. Với β = 0,9, con số này gấp khoảng 10 lần lr.

Đó là lý do khi bật momentum 0,9 mà giữ nguyên lr, mô hình có thể đột nhiên dao động hoặc phân kỳ. Khi so sánh có/không momentum, hãy nhớ hai lần chạy thực ra đang có bước đi khác nhau.

## 5. Accuracy chưa đủ: precision, recall, F1 theo từng lớp

GTSRB lệch lớp: lớp đông nhất nhiều mẫu hơn lớp hiếm khoảng 10 lần. Accuracy chung có thể cao trong khi một vài biển báo hiếm bị nhận sai gần hết.

Với mỗi lớp c:

- **Precision** = trong các ảnh mô hình gọi là c, tỉ lệ đúng là c.
- **Recall** = trong các ảnh thực sự là c, tỉ lệ mô hình tìm ra.
- **F1** = trung bình điều hoà của precision và recall.
- **Macro-F1** = trung bình F1 của 43 lớp, mỗi lớp nặng như nhau. Lớp hiếm vì thế không bị lớp đông "che".

Mô hình tốt của labkit (1 lớp ẩn 512, chuẩn hoá, momentum 0,9, 20 epoch) đạt **accuracy 91,9%** nhưng **macro-F1 90,6%**. Năm lớp yếu nhất:

| Lớp | Tên | Precision | Recall | F1 |
|---|---|---|---|---|
| 40 | Roundabout mandatory | 0,86 | 0,40 | 0,55 |
| 19 | Dangerous curve left | 0,84 | 0,53 | 0,65 |
| 34 | Turn left ahead | 1,00 | 0,52 | 0,68 |
| 37 | Go straight or left | 1,00 | 0,57 | 0,72 |
| 21 | Double curve | 0,85 | 0,77 | 0,81 |

Ba trong năm lớp yếu nhất (40, 34, 37) là biển hiệu lệnh chỉ hướng, chỉ khác nhau ở chiều mũi tên; hai lớp còn lại (19, 21) là biển cảnh báo đường cong. Giả thuyết: đặc trưng HOG cộng màu khó tách mũi tên và đường cong khác chiều. Bảng F1 chưa chứng minh điều này; mở `L.viz.confusions` xem các lớp đó có thật sự bị nhầm sang nhau không.

Recall thấp nghĩa là mô hình **bỏ sót**. Với biển báo giao thông, bỏ sót thường nguy hiểm hơn báo nhầm: biển STOP (lớp 14) ở đây có recall 0,99, nhưng đó là điều cần kiểm tra, không được giả định. `L.viz.confusions` cho biết mỗi lớp yếu bị nhầm sang lớp nào.

## Nguồn

- X. Glorot, Y. Bengio. *Understanding the difficulty of training deep feedforward neural networks*. AISTATS 2010, PMLR 9:249–256. <https://proceedings.mlr.press/v9/glorot10a.html>
- K. He, X. Zhang, S. Ren, J. Sun. *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*. ICCV 2015. <https://arxiv.org/abs/1502.01852>
- S. Ioffe, C. Szegedy. *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015. <https://arxiv.org/abs/1502.03167>
- L. Lu, Y. Shin, Y. Su, G. E. Karniadakis. *Dying ReLU and Initialization: Theory and Numerical Examples*. 2019. <https://arxiv.org/abs/1903.06733>
- Ý tưởng thí nghiệm (độ sâu × hàm kích hoạt, so sánh khởi tạo, đánh giá theo lớp) tham khảo từ tài liệu khoá AIO 2025 của AI VIET NAM, các tuần M06W03, M07W01 và M08W02. Nội dung và số liệu ở đây được viết và đo lại riêng cho labkit.
