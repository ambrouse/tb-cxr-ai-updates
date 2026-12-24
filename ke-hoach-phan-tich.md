# Kế hoạch phân tích (Việc 1)

- **Ngày viết:** 22/12/2026
- **Trạng thái:** ĐÃ KHOÁ ngày 22/12/2026 (Bảo duyệt, xem mục 10)
- **Đăng ký OSF:** chưa có. Điền số đăng ký vào đây: ______

Sau khi khoá, không sửa các mục 1–8. Thay đổi nào cũng ghi vào mục 9 kèm ngày, lý do, và đã xem số liệu hay chưa.

## 1. Đã biết gì trước khi viết

**Đã biết**, vì đã đọc bài gốc (Codlin và cộng sự, doi 10.1371/journal.pdig.0000813):

- Toàn bộ số tổng của Bảng 4 (xem mục 4, bước 1) và AUC: 0,76 (bản cũ), 0,78 (bản mới).
- 26,4% người Xpert dương tính có điểm bản cũ dưới 0,50; với bản mới là 10,4%.
- AUC bản mới tăng rõ ở người từng mắc lao (0,67 lên 0,73), gần như không đổi ở người chưa từng mắc (0,81 và 0,81).
- 35,2% người trong bộ dữ liệu từng điều trị lao; 79,9% từ 55 tuổi.

**Chưa biết:** điểm từng người, số ca bị mất, tên các cột trong CSV. Tại ngày viết, CSV chưa có trong thư mục dự án và chưa được mở.

Về số học, số ca bị mất ở ngưỡng 0,480 chỉ có thể từ 0 đến 27.

## 2. Định nghĩa

| Từ | Nghĩa |
|---|---|
| Người bệnh | Người có Xpert Ultra dương tính theo cột kết quả trong CSV (bài gốc: 280 người) |
| Được máy báo | Điểm **lớn hơn hoặc bằng** ngưỡng |
| Ca bị mất | Người bệnh, bản cũ báo, bản mới không báo |
| Ca được thêm | Người bệnh, bản cũ không báo, bản mới báo |
| Tỉ lệ mất | Số ca bị mất / số người bệnh bản cũ báo |
| Số xét nghiệm | Tổng số người được máy báo |

Mỗi người tính một lần. Nếu một người có nhiều dòng, dừng lại và tìm hiểu trước khi đếm.

## 3. Số chính và mốc quyết định

**Số chính, chỉ một:** số ca bị mất giữa bản 3.1.0.0 ở ngưỡng 0,217 và bản 3.9.0.1 ở ngưỡng 0,480, chia cho 253, kèm khoảng tin cậy 95% Clopper–Pearson.

| Số ca mất | Tỉ lệ | Khoảng tin cậy 95% | Làm gì |
|---|---|---|---|
| 0–2 | 0–0,8% | cận trên không quá 2,83% | Dừng. Bảo chọn giữa bài ngắn và đổi đề tài |
| 3–6 | 1,2–2,4% | cận dưới 0,25–0,88% | Chưa rõ. Làm Việc 3, chỉ đi tiếp nếu vượt mức nhiễu (mục 6) |
| từ 7 | từ 2,8% | cận dưới từ 1,12% | Làm đủ bài |

Mốc 1% do ta tự đặt, không lấy từ tài liệu y khoa. Trong bài phải viết đúng như vậy.

Chỉ số chính này quyết định đi hàng nào. Các số phụ ở mục 4 không được dùng để đổi quyết định.

## 4. Việc 2: đếm trên phần mềm thật

**Bước 0. Viết mã trước.** Viết và chạy thử trên dữ liệu giả. Khi mở CSV chỉ sửa tên cột.

**Bước 1. Dựng lại Bảng 4.** Phải khớp từng số:

| Bản | Ngưỡng | Bắt đúng | Báo nhầm | Bỏ sót | Đúng là không bệnh |
|---|---|---|---|---|---|
| 3.1.0.0 | 0,217 | 253 | 1.315 | 27 | 1.113 |
| 3.9.0.1 | 0,217 | 270 | 1.868 | 10 | 560 |
| 3.9.0.1 | 0,480 | 253 | 1.380 | 27 | 1.048 |

Không khớp thì thử đúng hai cách, theo thứ tự: "lớn hơn hẳn" thay cho "lớn hơn hoặc bằng", rồi làm tròn điểm tới 3 chữ số. Vẫn không khớp thì dừng, báo Bảo, chưa đếm ca mất.

**Bước 2. Chia 280 người bệnh thành 4 nhóm:** cả hai bản báo, bị mất, được thêm, cả hai bỏ sót. Tính số chính.

**Bước 3. Các số phụ:**

1. **Bootstrap theo người**, 10.000 lần, hạt giống ngẫu nhiên 20261222. Mỗi lần giữ ngưỡng cũ 0,217 và chọn lại ngưỡng mới: ngưỡng cao nhất mà bản mới vẫn bắt được ít nhất bằng số người bệnh bản cũ bắt. Báo khoảng 2,5%–97,5% của tỉ lệ mất.
2. **Cùng số xét nghiệm:** ngưỡng mới là mức thấp nhất mà bản mới báo không quá 1.568 người. Đếm lại ca mất và ca được thêm.
3. **Giữ ngưỡng cũ 0,217 cho bản mới:** đếm ca mất và ca được thêm; so 253 với 270 bằng McNemar chính xác. Không dùng McNemar ở ngưỡng 0,480: hai bản cùng bắt 253 người nên p luôn bằng 1.
4. **Mốc để hiểu con số:** nếu hai bản bỏ sót độc lập với nhau thì mất khoảng 24 người (253 × 27 / 280 = 24,4).
5. **Ca mất có sát ngưỡng không:** chia theo điểm cũ, "sát" là 0,217 tới dưới 0,50, "rõ" là từ 0,50 (ngưỡng mặc định nêu trong bài gốc). Từ số đã công bố, hai nhóm này có khoảng 47 và 206 người.
6. **Bỏ người từng mắc lao:** đếm lại ca mất. Lý do: người từng điều trị lao có thể còn dương tính với Xpert dù đã khỏi, nên một số "ca mất" có thể không phải ca bệnh thật.
7. **Theo nhóm:** giới, từ 55 tuổi hay dưới, tiền sử lao, triệu chứng, hệ máy nếu CSV có. Chỉ mô tả, không kiểm định.

**Dữ liệu thiếu:** ai thiếu điểm hoặc thiếu Xpert thì báo số lượng và loại khỏi phép đếm. Bảng 4 có đủ 2.708 người nên dự kiến không ai thiếu. Thiếu thông tin nhóm thì xếp vào "không rõ". Không điền số thay thế.

## 5. Cỡ mẫu

Cỡ mẫu cố định vì dữ liệu có sẵn. Với 253 người, khoảng tin cậy còn rộng: mất 7 người là 1,12–5,62%, mất 15 người là 3,36–9,59%.

## 6. Việc 3: mức nhiễu do seed trên model mở

- Train một model gốc ở nơi cũ. Train lại y hệt, chỉ đổi seed, 5 lần. Cập nhật sang nơi mới cũng 5 lần với 5 seed đó.
- Mọi phép so đều chấm trên TP.HCM. Mỗi người chỉ được chấm bởi model chưa thấy họ khi train hoặc khi chọn cấu hình.
- **Cùng số xét nghiệm:** trong mỗi phần kiểm tra, model gốc báo bao nhiêu người thì model khác cũng lấy đúng bấy nhiêu người có điểm cao nhất. Cách này chỉ dùng điểm, không dùng nhãn bệnh.
- Ngưỡng của model gốc chọn trên tập kiểm tra ở nơi cũ, để đạt độ nhạy 90%.
- **Vượt mức nhiễu** khi (tỉ lệ mất trung bình của cập nhật) trừ (tỉ lệ mất trung bình của chỉ đổi seed) có khoảng tin cậy 95% nằm hẳn trên 0, bootstrap ghép cặp theo người, 10.000 lần.

## 7. Việc 4: so các cách cập nhật

- **Mốc đứng yên:** không cập nhật, hoặc chỉ chỉnh ngưỡng. Ở cùng số xét nghiệm, hai cách này là một: báo đúng những người cũ, nên luôn mất 0 người. Vì vậy cách cập nhật phải thắng mốc này ở **số người bệnh bắt được**, không phải ở số ca mất.
- **So sánh chính, chỉ một:** cách của ta với Focal Distillation, về tỉ lệ mất, ở cùng số xét nghiệm.
- **So sánh phụ:** với train lại toàn bộ, LoRA, LwF, mỗi nơi một nhánh. Chỉnh Holm cho 4 phép so.
- Chọn expert, siêu tham số và số bước train trên tập validation, không trên phần kiểm tra. Các cách được cùng số lần thử cấu hình.

**Chỉ được viết "giảm ca mất" khi đủ cả ba:**

1. Khoảng tin cậy 95% của chênh lệch tỉ lệ mất so với Focal Distillation nằm hẳn dưới 0.
2. Độ nhạy không thấp hơn Focal Distillation quá 2 điểm phần trăm. Xét theo con số ước lượng, vì 280 người không đủ để chứng minh chặt hơn; vẫn phải báo khoảng tin cậy.
3. Bắt được nhiều người bệnh hơn model không cập nhật. Nếu không, tốt nhất là đừng cập nhật.

Không đủ thì viết thành bài đo lường, không viết thành bài phương pháp.

## 8. Không được kết luận

- Không suy ra tỉ lệ cho cả cộng đồng. Người được xét nghiệm chủ yếu là người bác sĩ đọc phim nghi lao.
- **Không nói đạt hay không đạt mục tiêu WHO (độ nhạy 90%, độ đặc hiệu 70%).** Tác giả bài gốc viết rõ bộ dữ liệu này không dùng để xét mục tiêu đó, cũng không dùng để chọn ngưỡng cho chương trình thật. Chỉ được nhắc mục tiêu WHO ở phần bối cảnh.
- Không nói ca mất là do lỗi của phần mềm. Không có kết quả chạy lặp nên chưa tách được dao động của máy.
- Không gọi kết quả theo nhóm nhỏ là bằng chứng.

## 9. Thay đổi sau khi khoá

| Ngày | Đổi gì | Lý do | Đã xem số chưa |
|---|---|---|---|
| | | | |

Chi tiết kỹ thuật của Việc 3 và 4 (kiến trúc expert, tốc độ học, cách chia dữ liệu) sẽ ghi thành phụ lục trước khi train, và ghi rõ rằng lúc đó đã biết kết quả Việc 2.

## 10. Duyệt

Bảo duyệt ngày: 22/12/2026, trước khi tải và mở CSV.
