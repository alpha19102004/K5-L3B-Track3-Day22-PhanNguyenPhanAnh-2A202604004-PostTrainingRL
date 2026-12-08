"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if (any(not isinstance(data, dict) for data in (a, b, families))
            or not a or a.keys() != b.keys() or a.keys() != families.keys()
            or any(not isinstance(key, str) or not key for key in a)
            or any(not _finite(value) for data in (a, b) for value in data.values())
            or any(not isinstance(value, str) or not value for value in families.values())
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("invalid paired bootstrap inputs")
    grouped = defaultdict(list)
    deltas = []
    for task_id in sorted(a):
        delta = a[task_id] - b[task_id]
        grouped[families[task_id]].append(delta)
        deltas.append(delta)
    groups = [grouped[family] for family in sorted(grouped)]
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        sample = [group[rng.randrange(len(group))] for group in groups for _ in group]
        means.append(sum(sample) / len(sample))
    means.sort()
    return (sum(deltas) / len(deltas), means[math.ceil(0.025 * iters) - 1],
            means[math.ceil(0.975 * iters) - 1])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if (not isinstance(rows, list) or not isinstance(k_list, (list, tuple))
            or any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("invalid rows or k_list")
    checkpoints = defaultdict(list)
    pairs = defaultdict(list)
    seen = set()
    for row in rows:
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(key), str) or not row[key] for key in ("checkpoint", "family", "id"))
                or any(type(row.get(key)) is not bool for key in ("greedy", "formatted", "truncated"))
                or type(row.get("correct")) is not int or row["correct"] not in (0, 1)
                or any(type(row.get(key)) is not int or row[key] < 0 for key in ("length", "sample_idx"))):
            raise ValueError("invalid scored completion schema")
        key = (row["checkpoint"], row["id"])
        sample_key = (*key, row["sample_idx"])
        if sample_key in seen:
            raise ValueError("duplicate sample index")
        seen.add(sample_key)
        pairs[key].append(row)
        checkpoints[row["checkpoint"]].append(row)
    for group in pairs.values():
        n = sum(not row["greedy"] for row in group)
        if (len({row["family"] for row in group}) != 1 or n < 1
                or sum(row["greedy"] for row in group) != 1 or any(k > n for k in k_list)):
            raise ValueError("each task needs one family, sampled completions and exactly one greedy")

    def summary(group):
        tasks = defaultdict(list)
        for row in group:
            if not row["greedy"]:
                tasks[row["id"]].append(row["correct"])
        result = {f"pass_at_{k}": sum(pass_at_k(len(values), sum(values), k) for values in tasks.values()) / len(tasks)
                  for k in k_list}
        greedy = [row["correct"] for row in group if row["greedy"]]
        result.update(greedy_accuracy=sum(greedy) / len(greedy),
                      format_rate=sum(row["formatted"] for row in group) / len(group),
                      truncation_rate=sum(row["truncated"] for row in group) / len(group),
                      mean_length=sum(row["length"] for row in group) / len(group))
        return result

    result = {}
    for checkpoint in sorted(checkpoints):
        group = checkpoints[checkpoint]
        families = sorted({row["family"] for row in group})
        result[checkpoint] = summary(group) | {
            "by_family": {family: summary([row for row in group if row["family"] == family]) for family in families}}
    return result
