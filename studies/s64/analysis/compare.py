from collections import defaultdict
import json
import numpy as np
from report import R, load
from measure import PRIMARY, B, run, panel_boot
import csv


def native(cells):
    d = defaultdict(list)
    count = 0
    for c in cells:
        ans, ms, n = c["native"][1]
        r = c["runs"][1]["risk"].at(ms)
        if r.status == "supported":
            count += 1
            d[c["tag"], c["task"].rsplit("_", 1)[0]].append(
                [100 * ans.mean(), 100 * r.answer.mean(), ms, n, r.n]
            )
    tags = sorted(
        {
            t
            for t, k in d
            if all((t, k0) in d for k0 in ["hellaswag", "mmlu", "social", "wino"])
        }
    )
    res = [np.mean(v, 0) for (t, k), v in d.items() if t in tags]
    return dict(
        packets_supported=count,
        tags=tags,
        packets_used=sum(len(v) for (t, k), v in d.items() if t in tags),
        pabee_risk_ms_nP_nR=np.mean(res, 0).tolist() if res else None,
    )


def main():
    c, g, models, meta = load()
    assert len(models) == 22 and len(c) == 1760 and meta["count"] == 1
    a = dict(
        models=models,
        device=meta["device"],
        n_boot=B,
        native=native(c),
        fix=int(sum(x["fix"].sum() for x in c)),
        harm=int(sum(x["harm"].sum() for x in c)),
        mismatch=sum(x["mismatch"] for x in c),
        cache_error=max(x["cache_error"] for x in c),
    )
    a["primary"] = run(c, keys=PRIMARY, heavy=True)[0]
    p = a["primary"]
    for label, rep, mode, quota in [
        ("first", 0, "common", 32),
        ("third", 2, "common", 32),
        ("fixed", 1, "fixed", 32),
        ("q16", 1, "common", 16),
        ("q48", 1, "common", 48),
    ]:
        a[label] = run(c, rep, mode, PRIMARY, quota=quota)[0]
    a["panel"] = panel_boot(c, PRIMARY)
    with (R / "models.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "family", "risk_fit_ms", "linear_fit_ms"] + PRIMARY)
        for t, v in models.items():
            w.writerow(
                [t, v["family"], v["fit_ms"], v["clf_ms"]]
                + [p["tests"][k]["tags"].get(t) for k in PRIMARY]
            )
    (R / "results.json").write_text(json.dumps(a, indent=2, allow_nan=False))
    print(
        "packets",
        p["used"],
        p["shifted"],
        "budget",
        p["avg_cap_ms"],
        "mismatch",
        a["mismatch"],
        a["native"],
    )
    lines = [
        "# S64. Двенадцать правил на одном устройстве",
        "",
        f"Совместный диапазон времени у {p['used']} из 1760 пакетов. Ориентир сдвинут у {p['shifted']}. Бюджет в среднем {p['avg_cap_ms']:.2f} мс. Risk даёт {p['accuracy']['risk']:.4f}% при {p['mean_n']['risk']:.2f} продолжения на пакет. Интервалы по вопросам с поправкой на десять внешних правил. Для внутреннего Forecast дан обычный парный 95% интервал. Разности точности в п.п.",
        "",
        "| Правило | Точность, % | Продолжений | Δ Risk | ДИ | Выше / ниже / равно | Δ без Inkling и Ouro |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for key, r in p["tests"].items():
        m = key.split("-")[1]
        lo, hi = r["ci95" if m == "forecast" else "simultaneous"]
        lines.append(
            f"| {m} | {p['accuracy'][m]:.4f} | {p['mean_n'][m]:.2f} | {r['mean']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {'/'.join(map(str,r['counts']))} | {r['other17']:+.3f} |"
        )
    lines += [
        "",
        "Протокол в studies/s64/PLAN.md · [Модели](models.csv) · [Все замеры и интервалы](results.json)",
        "",
        "Сопоставлены функции выбора одного дополнительного цикла. Общий бюджет задаёт порог в пакете, включая дозаполнение для PABEE. Отдельная проверка собственного бинарного решения PABEE без дозаполнения есть в разделе native, только там, где измеренное время поддерживает интерполяцию Risk. Стоимость калибровки вынесена отдельно. Перенос на новые задачи не проверялся.",
    ]
    (R / "REPORT64.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:17]))


if __name__ == "__main__":
    main()
