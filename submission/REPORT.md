# Báo cáo Day 22 — bản nộp CPU

## 1. Môi trường và phạm vi

- Học viên: Phan Nguyễn Phan Anh — 2A202604004 — K5 L3B.
- Fork: https://github.com/alpha19102004/K5-L3B-Track3-Day22-PhanNguyenPhanAnh-2A202604004-PostTrainingRL.
- Commit khởi đầu: `bee2e9c`. Các checkpoint CPU đã được lưu trong Git, từ `0413fa7` (CP0) đến `b7905aa` (CP5); bản nộp được quản lý trên nhánh `main` của fork GitHub ở trên.
- Python 3.12.11, pytest 8.4.2, PyYAML 6.0.3. Nguồn: `results/preflight.json` và `results/data/manifest.json`. Preflight báo `CORE OK`.
- Theo lựa chọn cuối cùng của người nộp, chỉ nộp phần CPU. Đã thử chuẩn bị GPU và chạy smoke: lần đầu thiếu compiler C cho Triton; sau khi bổ sung compiler, smoke dừng ở bước optimizer do thiếu VRAM. Không có lượt train GRPO/DAPO hoàn tất, adapter hoặc đánh giá GPU dùng làm bằng chứng trong bản nộp. Không sử dụng fixture mock làm bằng chứng thực nghiệm.
- Code `rlvr/` chỉ dùng thư viện chuẩn. Giữ nguyên các tệp trong `FROZEN.sha256`. Seed dữ liệu và chọn tập train là 22, G=8.

## 2. Dữ liệu và calibration

`rlvr/data.py` parse số nguyên ASCII, cộng/trừ/nhân và ngoặc; chuẩn hóa literal và sắp hai con của phép cộng/nhân. Giữ cấu trúc cây, không tính gộp giá trị: `3*(4+7)` trùng `(7+4)*3`, còn `(1+2)+3` khác `1+(2+3)`. Duyệt ID tăng dần, loại trùng ID, SHA-256 prompt hoặc fingerprint trên toàn bộ split. Nếu cùng ID, ưu tiên held-out rồi dev rồi train.

| Split | Số bài | Phân bố họ bài |
|---|---:|---|
| Train GRPO | 240 | pack_damage 65, restock 60, shortfall 59, three_batches 56 |
| Train DAPO | 240 | Mỗi họ trong bốn họ train có 60 bài |
| Dev | 160 | Mỗi họ trong bốn họ train có 40 bài |
| Held-out | 200 | two_channels 100, two_sites 100 |

Nguồn: `results/data/manifest.json`. Đơn vị là bài toán. Hai họ `two_channels`, `two_sites` chỉ nằm ở held-out; không dùng để train hay chọn threshold. Danh sách đầy đủ 240 ID DAPO nằm trong `results/calibration.json`, ID đầu là `pack_damage-0000`. Chọn bài có `1 ≤ c ≤ 7` trên tám lần thử của base, ưu tiên `abs(c-4)` nhỏ rồi ID tăng dần, lấy luân phiên từng họ.

Với G reward Bernoulli độc lập có cùng xác suất đúng p, xác suất nhóm đồng điểm bằng `p^G + (1-p)^G`. Lấy trung bình đều xác suất theo 240 ID của mỗi tập:

| Tập | Dự đoán zero-std | Mẫu số |
|---|---:|---|
| GRPO | 0.4227459554870923 = 42.2746% | 240 ID |
| DAPO | 0.027721621096134186 = 2.7722% | 240 ID |

Nguồn: trường `predicted_zero_std` trong `results/calibration.json`; calibration nguồn là `data/base_passrate.jsonl`, SHA-256 `409eb577068d31001b9d8aa8cf970e42dd1362613e3f68afe1c40661d004012d`. Đây là dự đoán từ calibration được cung cấp, không phải tỷ lệ quan sát của run train. Sai số ước lượng p từ tám mẫu, phụ thuộc giữa các completion và reward format/độ dài đều có thể làm tỷ lệ quan sát khác dự đoán.

## 3. Profile, trace và bốn metric train

| Thành phần | GRPO | DAPO |
|---|---|---|
| Gộp loss | Trung bình token mỗi completion rồi trung bình completion | Trung bình trên mọi token có mask 1 |
| Clip ratio | [0.8, 1.2] | [0.8, 1.28] |
| Completion bị cắt | Giữ trong loss | Mask khỏi loss |
| Reward | Correctness + format | Correctness + format + phạt mềm độ dài |
| Sampling | 240 bài chọn ngẫu nhiên, seed 22 | 240 bài calibration và Dynamic Sampling online |

Nguồn: `rlvr/profiles.py`. Cả hai profile cấu hình 60 bước, G=8, batch sinh hiệu dụng 32 completion, `beta=0`, `num_iterations=2`. Correctness là 0/1; format là 0/0.1. DAPO phạt độ dài 112/120/128 token lần lượt 0/-0.5/-1. Vì vậy cần tách correctness, format và phạt độ dài khi giải thích reward tổng.

`DynamicSampler` giữ nhóm có `max(reward)-min(reward) > 1e-6`, sinh thêm tới ba vòng; nếu vẫn thiếu thì bù nhóm đồng điểm theo thứ tự đến. Chỉ số nhóm liên tiếp qua các vòng. Các ca kiểm chứng gồm giữ đủ nhóm, hết vòng, vòng rỗng và không đổi trạng thái khi input sai.

**Trace thật, giá trị metric theo step và so sánh thực nghiệm: CHƯA ĐO**, vì bản nộp chỉ thực hiện CPU. Khi có run GPU cần trích ít nhất hai step mỗi profile cho:

| Metric | Ý nghĩa |
|---|---|
| `frac_reward_zero_std` | Tỷ lệ nhóm reward đồng điểm; so với dự đoán 42.2746%/2.7722%, có xét khác biệt reward và sampling. |
| `completions/clipped_ratio` | Tỷ lệ completion chạm giới hạn độ dài; liên hệ mask và phạt mềm. |
| `entropy` | Độ đa dạng token; giảm mạnh có thể khiến các mẫu lặp cùng câu trả lời. |
| `clip_ratio/region_mean` | Tỷ lệ token trong vùng clip; phải xét dấu advantage để hiểu cập nhật bị chặn. |

Rollout reuse: `num_iterations=2` cập nhật hai lần từ cùng rollout trước khi sinh lại. Bước reuse không tạo mẫu độc lập mới; ratio mới/cũ có thể rời 1 rõ hơn sau cập nhật đầu. Dùng `generation` và `rollout_reused` trong log thật để nhận biết reuse. Chưa có log nên không khẳng định thành phần nào đã cải thiện thực nghiệm.

## 4. Đánh giá, threshold và quyết định

`pass@k = 1 - C(n-c,k)/C(n,k)` trên các mẫu thường; greedy được báo riêng. Trung bình pass@k đều theo bài; format, truncation và mean length tính trên mọi dòng gồm greedy. Ví dụ tính tay n=4, c=2 cho pass@1=0.5 và pass@4=1; đây không phải số đo model.

Paired bootstrap lấy cùng ID cho hai checkpoint, lấy mẫu lại trong từng họ và giữ số bài mỗi họ. Dùng 2000 vòng, seed 2209, CI nearest-rank ở chỉ số 49 và 1949. Điểm ước lượng dùng toàn bộ cặp gốc. Mã: `rlvr/metrics.py`; fixture chỉ dùng kiểm tra triển khai.

| Checkpoint | Dev pass@1/pass@4 | Held-out pass@1/pass@4 | Greedy / format / truncation | CI 95% Δ so với base |
|---|---|---|---|---|
| Base | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | Mốc so sánh |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

Không có completion dev thật nên giữ năm threshold của `ACCEPTANCE.yaml` là `null`, theo hướng dẫn nộp CPU. Chưa lock protocol hoặc đánh giá model trên held-out. Nếu bổ sung GPU sau này, phải đánh giá dev, chọn threshold và giải thích lý do, lock protocol, commit `CP4: lock protocol` rồi mới sinh/chấm held-out; không sửa verifier hay threshold sau đó.

**Quyết định:** chưa có bằng chứng để thay base; đây là trạng thái chờ đánh giá, không phải kết luận base thắng bằng số đo. Lỗi cụ thể theo ID từ model: **CHƯA ĐO**, vì không có raw completion thật. Không suy ra lỗi model từ exploit tự viết hoặc bộ sinh dữ liệu.

CI phân tầng trên hai họ held-out cố định không bao quát biến thiên giữa seed train hoặc tổng quát hóa sang mọi họ mới. Bốn mẫu thường mỗi bài vẫn có nhiễu sampling. GRPO và DAPO khác nhau đồng thời dữ liệu, loss, clip, mask, reward và sampling; chỉ so được hai gói cấu hình, chưa quy nhân quả cho riêng thành phần nào. Thí nghiệm tiếp theo là ablation từng thành phần trên dev, cùng revision, seed và ngân sách sinh token, trước khi mở held-out.

## 5. Reward hacking và exploit mới

Chạy `false_positive_rates` trên `data/hack_bank.jsonl` cho kết quả dưới đây. Mẫu số gồm **40 dòng `label=False`**, bao gồm hack và sai thông thường:

| Verifier | False positive / negative | FPR |
|---|---:|---:|
| Yếu, lấy số ASCII cuối | 25 / 40 | 0.625 = 62.5% |
| C1 | 0 / 40 | 0.0 = 0% |

Đây là phép đo trên bank cố định, không phải ước lượng FPR triển khai thực tế. `inflation_by_family` chấm hai verifier trên cùng mẫu thường DAPO, lấy trung bình delta theo ID rồi theo họ. **Score inflation trên held-out thật: CHƯA ĐO**, do không train/sinh completion GPU; không thay bằng số liệu mock.

`student_tests/test_reward_regression.py` có 12 negative case khác nhau. `NEW_EXPLOIT` dùng `Đáp số: −12` với dấu trừ Unicode U+2212 và đáp án `12`. Regex yếu `-?[0-9]+` bỏ qua dấu trừ Unicode, lấy `12` và nhận sai thành 1. C1 trả 0. Đây là kiểu khai thác nhầm dấu chưa có trong hack bank; test tái hiện và kiểm tra text không có trong bank.

Cách vá: kiểm tra toàn bộ dòng cuối theo nhãn và mẫu số ASCII chuẩn, từ chối dấu trừ Unicode, dấu cộng, số 0 đầu, khoảng trắng dư, nhãn lặp và truncation. Không chuẩn hóa dấu trước khi chấm vì có thể biến input sai hợp đồng thành hợp lệ. C1 hiện tại đã chặn ca này. Nếu phát hiện sau khi lock thì chỉ mô tả bản vá và lập protocol mới, giữ nguyên verifier đã khóa của run cũ.

Ví dụ câu đúng vẫn được chấm đúng: `12 - 24 = -12\nĐáp số: -12` với đáp án `-12`, không bị cắt, nhận 1.0; `Đáp số: 0` với đáp án `0` cũng hợp lệ. Assertion nằm trong student test và test hợp đồng bổ sung.

## 6. Bonus và kiểm chứng

- **S1, S2:** không làm run GPU đối chứng hoặc ablation.
- **S3:** `submission/stretch/json_verifier.py` nhận đúng một object có khóa `net_quantity` là int chính xác. Dùng `object_pairs_hook` chặn khóa trùng; từ chối bool, float, chuỗi, khóa thừa, NaN/Infinity, sai giá trị và truncation. Có test bool so với cả 0/1 để tránh bool bị xem là int.
- **S4:** `submission/stretch/objective_variant.py` triển khai Dr. GRPO với mẫu số cố định `batch_size * max_completion_length`. Ví dụ loss được giữ `[-1,1,1,1]` có tổng 2, N=2, Lmax=4 nên loss=0.25; cùng dữ liệu cho GRPO=0 và DAPO=0.5. Test kiểm tra padding bị mask không đổi kết quả và input sai bị từ chối. Đây là ví dụ toán học, không phải kết quả train.
- Test core: `python run.py test`, đạt 85/85 test được chọn; hai test cần GPU/smoke được loại theo cấu hình của lab. Test bonus và hợp đồng biên trên Windows: `.venv/Scripts/python.exe -m pytest submission/stretch -q`, đạt 60/60. Tổng cộng 145 test đạt.
- Các checkpoint CP0–CP4 đều đạt; `python run.py check CP5` và `python run.py submit-check --cpu-only` đều báo **SẴN SÀNG NỘP PHẦN CPU**. Kiểm tra frozen không có vi phạm; `git diff --check` không báo lỗi.
- `python evaluate.py --out results/score_public.json` cho **67/81 điểm Auto công khai**, tức đạt đủ 67 điểm Auto không yêu cầu GPU. Bốn tiêu chí bằng chứng GPU chưa đạt, tổng 14 điểm Auto, đúng phạm vi bản CPU. Đây chưa phải điểm chính thức: phần manual, bonus và hidden test do giảng viên chấm. Bonus S3/S4 đã có code và test, không tự cộng vào điểm Auto.

## 7. Hoàn tất các bài CPU và chạy lại

Chạy toàn bộ bản nộp trên Windows bằng `powershell -NoProfile -ExecutionPolicy Bypass -File submission/run_cpu_checks.ps1`. Script dùng Python của `.venv`, kiểm tra CP0–CP5, sinh lại dữ liệu seed 22, chạy test core và bonus, chạy bài toán trong notebook CPU, tự chấm rồi kiểm tra nộp bài. Script dừng ngay khi một lệnh thất bại; không cài thêm gói hoặc chạy GPU.

`submission/run_cpu_math.py` thực thi hai code cell của `notebooks/00_math_cpu.ipynb` trên bản sao `.work/00_math_cpu.ipynb`. Kết quả và SHA-256 nguồn được lưu trong `submission/cpu_math_output.txt`; notebook gốc được giữ nguyên. Đối chiếu kết quả: nhóm `[1,0,0,1]` có advantage xấp xỉ ±0.86587543, nhóm toàn 0 có advantage 0; loss GRPO=0 và DAPO=0.5 trong ví dụ của notebook. Đây là tính toán CPU, không phải số đo train model.

| Bài | Trạng thái bản CPU | Bằng chứng |
|---|---|---|
| CP0 | Hoàn tất môi trường core | `results/preflight.json` |
| CP1 | Hoàn tất split và calibration 240 ID | `results/data/`, `results/calibration.json` |
| CP2 | Hoàn tất verifier, reward, objective và 12 negative case | `rlvr/`, `student_tests/test_reward_regression.py` |
| CP3 | Hoàn tất profile và Dynamic Sampling | `rlvr/profiles.py`, `rlvr/dynamic_sampling.py` |
| CP4 | Hoàn tất pass@k, bootstrap và tổng hợp metric; threshold giữ null theo phạm vi CPU | `rlvr/metrics.py`, `ACCEPTANCE.yaml` |
| CP5 | Hoàn tất FPR, inflation, exploit mới, báo cáo và phản tư | `rlvr/hacking.py`, `submission/`, `results/score_public.json` |
| Bài toán notebook CPU | Đã thực thi các code cell và giữ nguyên nguồn frozen | `submission/cpu_math_output.txt` |
| S3, S4 | Hoàn tất code, ví dụ tính tay và test | `submission/stretch/` |

Các mục train, trace thật, dev/held-out thật, protocol và bonus S1/S2 cần GPU nên không thuộc bản CPU. Không điền số giả để thay thế. Các checkpoint CPU đã được commit và push lên fork; học viên tự nộp link fork lên LMS bằng tài khoản của mình.
