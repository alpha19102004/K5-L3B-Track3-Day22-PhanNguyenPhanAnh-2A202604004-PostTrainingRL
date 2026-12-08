# Phản tư Day 22 — bản CPU

## 1. Nhóm zero-std

Với tám reward Bernoulli độc lập cùng p=0.95, xác suất zero-std là `0.95^8 + 0.05^8 = 0.6634204313281248`, khoảng **66.3420% nhóm**. Reward đồng nhất làm mọi advantage bằng 0. Khi beta=0, nhóm đó đóng góp gradient policy bằng 0, kể cả khi ratio bị clip, vì surrogate nhân với advantage bằng 0.

Cùng correctness chưa chắc cùng tổng reward nếu format hoặc phạt độ dài khác nhau, nên công thức chỉ là mốc Bernoulli. Trên calibration 240 ID, dự đoán GRPO=42.2746%, DAPO=2.7722%; nguồn `results/calibration.json`. So với `frac_reward_zero_std` thật: **CHƯA ĐO**, vì chỉ thực hiện CPU.

## 2. Format hay năng lực tính toán?

**CHƯA ĐO** mức tăng vì không có completion thật của ba checkpoint. Cần báo riêng format rate, correctness, truncation và phạt độ dài. Trên mẫu thường của mỗi checkpoint, tính `P(đúng | formatted) = số completion correct=1 và formatted=True / số completion formatted=True`. Dùng cùng split và ID; mẫu số 0 thì ghi không xác định. Greedy được báo riêng.

Theo pipeline, formatted chỉ kiểm tra parse được C1, nên completion bị cắt vẫn có thể formatted nhưng correctness=0. Có thể báo thêm accuracy trên formatted và không truncated để tách ảnh hưởng cắt. Format tăng mà accuracy có điều kiện không tăng gợi ý chủ yếu học hợp đồng trả lời. Chỉ accuracy có điều kiện tăng cũng chưa đủ nếu coverage format giảm. Không suy từ reward tổng sang năng lực tính toán.

## 3. Pass@1 và pass@4 có thể xếp hạng khác nhau

Pass@1 đo chất lượng một lần lấy mẫu; pass@4 đo khả năng có ít nhất một đáp án đúng trong bốn mẫu. Hai metric gộp phân bố độ khó khác nhau. Ví dụ lý thuyết: A có p=1 trên nửa bài và p=0 trên nửa còn lại, nên pass@1=0.5, pass@4=0.5. B có p=0.4 trên mọi bài, nên pass@1=0.4 nhưng pass@4=`1-0.6^4=0.8704`, với các lần lấy mẫu độc lập. Đây không phải số đo lab.

Entropy lớn hơn có thể tạo đa dạng nhưng không bảo đảm đa dạng đúng; entropy thấp có thể lặp cùng lỗi. Cần xem entropy cùng thành công theo ID dưới decoding cố định. Liên hệ bảng checkpoint thật: **CHƯA ĐO**. Trong lab chỉ có n=4 mẫu thường, pass@4 ước lượng theo bài là 0 hoặc 1; không coi bốn completion là bốn bài độc lập khi bootstrap.

## 4. CI và cỡ mẫu

CI 95% DAPO − GRPO chứa 0 hay không: **CHƯA ĐO**, chưa có run. Nếu CI chứa 0 thì chưa xác định được dấu chênh lệch ở mức này, không chứng minh hai model tương đương.

Với accuracy Bernoulli trên 200 bài độc lập cùng p, `SE = sqrt(p(1-p)/200)`. Ở p=0.5, SE≈0.03536, tức 3.54 điểm phần trăm; nửa độ rộng CI chuẩn 95%≈6.93 điểm phần trăm. Đây là tính toán lý thuyết cho một tỷ lệ, không phải CI paired của lab.

Đối với chênh lệch paired, đặt `d_i=score_DAPO_i-score_GRPO_i`, dùng `SE≈sd(d)/sqrt(N)` và xét thiết kế phân tầng. Muốn nửa độ rộng CI 95% khoảng 0.03, cần `N≥(1.96*sd(d)/0.03)^2`; ước lượng sd(d) từ dev/pilot. Nếu chỉ xét một tỷ lệ với p=0.5, công thức cho N=1068 bài sau làm tròn lên. Không áp con số này trực tiếp cho delta paired. Nếu mục tiêu là phát hiện delta=0.03 với power 80%, công thức xấp xỉ cần thêm z≈0.84: `(1.96+0.84)^2 * Var(d) / 0.03^2`.

Giả định: bài đại diện và độc lập trong thiết kế lấy mẫu, tỷ lệ họ ổn định, không chọn model/threshold bằng held-out, không xem completion cùng bài là bài độc lập. CI trên hai họ cố định không đo bất định khi chuyển sang họ mới hoặc seed train khác.

## 5. Nhiều thành phần cùng đổi

Chỉ so sánh được hai gói GRPO/DAPO theo protocol; chưa quy nguyên nhân cho loss token, Clip-Higher, reward, mask hay sampling. Phép đối chứng tiếp theo trên dev: GRPO làm control, bật từng cấu hình trong `configs/ablation/`, giữ model revision, seed, prompt, optimizer và ngân sách sinh token. Với Dynamic Sampling, báo thêm số nhóm sinh/bỏ/giữ/bù và wall time; cùng 60 bước chưa chắc cùng chi phí. Nếu đủ ngân sách, lặp nhiều seed. Chốt quy tắc trên dev trước khi mở held-out. Hiện không có kết quả ablation GPU.

## 6. Phát hiện verifier yếu bị khai thác

Báo động khi reward tăng nhưng accuracy C1 không tăng, FPR tăng hoặc `pass@1(weak)-pass@1(strict)` tăng, đặc biệt theo họ bài. Đọc raw completion theo ID để tìm nhãn lặp, mã phiếu bị hiểu nhầm là kết quả, sai dấu/format và truncation. Reward train chỉ tối ưu theo người chấm hiện tại, có thể tăng nhờ khai thác người chấm hoặc học format/độ dài.

Trên 40 negative của `data/hack_bank.jsonl`, weak FPR=25/40=62.5%, C1 FPR=0/40=0%; tính bằng `rlvr/hacking.py`. `NEW_EXPLOIT` U+2212 trong student test khiến weak bỏ dấu âm rồi nhận số dương. Đây chứng minh kẽ hở verifier, không chứng minh model đã học exploit. Inflation held-out và thí nghiệm train với verifier yếu: **CHƯA ĐO**, vì chỉ thực hiện CPU.

## 7. Khi chọn RLVR, SFT hoặc DPO

- **RLVR:** có thể kiểm chứng kết quả tự động đủ tin cậy, chẳng hạn tồn kho số nguyên, code có unit test hoặc SQL có kết quả đối chiếu. Thu đúng/sai, test pass, vi phạm hợp đồng và chi phí. Cần verifier chống exploit và bài có chênh lệch reward để học.
- **SFT:** có ví dụ đầu vào–đầu ra chất lượng, cần dạy format, quy trình hoặc hành vi cơ bản. Ví dụ chuẩn hóa phiếu kho thành JSON từ mẫu được nghiệp vụ duyệt. Tín hiệu là câu trả lời mẫu và token mục tiêu.
- **DPO:** chất lượng mang tính ưu tiên, khó viết verifier đúng/sai, ví dụ trả lời khách hàng rõ ràng và hữu ích. Thu cặp cùng prompt gồm câu được ưu tiên và câu bị loại, theo tiêu chí nhất quán. Không coi regex lấy số cuối là tín hiệu ưu tiên đáng tin.

Phân loại theo tín hiệu mà đề yêu cầu liên hệ slide 92. Slide gốc không có trong repository nên không trích nguyên văn hoặc khẳng định đã đối chiếu slide.

## Khai báo AI

Đã dùng **OpenAI Codex** để đọc yêu cầu/docstring, triển khai các hàm CP1–CP5, đề xuất exploit Unicode, viết negative test và test biên, thiết lập môi trường, bổ sung bonus S3/S4, chạy kiểm thử/tự chấm và soạn báo cáo/phản tư. Codex cũng viết script kiểm tra toàn bộ bản CPU và chạy các code cell của notebook CPU trên bản sao, lưu output có hash nguồn để đối chiếu. Hỗ trợ bao gồm sinh code và phân tích, không chỉ giải thích lỗi.

Kiểm lại bằng test công khai, test bổ sung trên input sai/biên, hash frozen, manifest seed 22 và lệnh tự chấm. Phân biệt phép đo trên dữ liệu, tính toán lý thuyết và mục GPU chưa đo; không dùng mock làm số liệu thực nghiệm. Người nộp cần đọc, hiểu và tự giải thích hợp đồng C1, std mẫu, clip khi advantage âm, loss theo token và bootstrap paired.
