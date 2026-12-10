"""
Порушення правил поведінки та ефективність реагування вчителів на уроках.
1 рядок = 1 порушення 1 учня.
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from IPython.display import display

SOURCE = "observations.csv"

COLUMN_MAP = {
    "дата": "date",
    "номер уроку": "lesson_number",
    "вчитель": "teacher",
    "предмет": "subject",
    "учень": "student_name",
    "порушення": "violation_type",
    "чи була реакція вчителя": "teacher_reaction",
    "тип реакції": "reaction_type",
    "кількість зауважень": "remarks_count",
    "чи припинив учень": "is_compliant",
    "етап уроку": "lesson_stage",
}

YES = "так"
NOT_NOTICED = "не помітила"

# 12 різних кольорів, щоб типи порушень не повторювалися на одній діаграмі
PALETTE = px.colors.qualitative.Plotly + ["#8C564B", "#7F7F7F"]


# ── Завантаження ─────────────────────────────────────────────────────────
def load(source: str) -> pd.DataFrame:
    df = pd.read_csv(source)
    df = df.rename(columns=lambda c: COLUMN_MAP.get(str(c).strip().lower(), c))
    for col in ["subject", "student_name", "violation_type", "teacher_reaction",
                "reaction_type", "is_compliant", "lesson_stage"]:
        df[col] = df[col].astype(str).str.strip()
    return df


# ── Розподіл порушень ────────────────────────────────────────────────────
def describe(df: pd.DataFrame) -> dict:
    res = {}

    # Розподіл порушень за типами
    res["types"] = df["violation_type"].value_counts()

    # Розподіл порушень за етапами уроку та предметами (% від порушень предмета)
    res["stage_subject_pct"] = pd.crosstab(df["lesson_stage"], df["subject"], normalize="columns") * 100
    res["stage_subject_n"] = pd.crosstab(df["lesson_stage"], df["subject"])

    # Розподіл типів порушень в розрізі учнів
    res["student_type"] = pd.crosstab(df["student_name"], df["violation_type"])

    # Розподіл кількості порушень учнів в розрізі уроків
    res["student_subject"] = pd.crosstab(df["student_name"], df["subject"])

    # Розподіл типів порушень в розрізі предметів
    res["subject_type"] = pd.crosstab(df["subject"], df["violation_type"])

    # Порівняння кількості порушень з кількістю зауважень по учням в розрізі предметів
    res["violations_vs_remarks"] = df.groupby(["student_name", "subject"]).agg(
        violations=("violation_type", "count"),
        remarks=("remarks_count", "sum"),
    )

    # Ключові висновки
    stages = ["пояснення матеріалу", "виконання завдання"]
    res["share_two_stages"] = df["lesson_stage"].isin(stages).mean() * 100
    top3 = df["student_name"].value_counts().head(3)
    res["top3_students"] = top3
    res["share_top3"] = top3.sum() / len(df) * 100
    return res


# ── Ефективність: C1, C2, C3, індекс ─────────────────────────────────────
def efficiency(df: pd.DataFrame, by: str) -> pd.DataFrame:
    d = df[df["reaction_type"] != NOT_NOTICED].copy()

    d["reaction_yes"] = (d["teacher_reaction"] == YES).astype(int)
    d["compliant_yes"] = ((d["is_compliant"] == YES) & (d["reaction_yes"] == 1)).astype(int)
    # зауваження лише там, де учень припинив після реакції
    d["remarks_until_stop"] = d["remarks_count"].where(d["compliant_yes"] == 1, 0)

    g = d.groupby(by).agg(
        violations_count=("violation_type", "count"),
        teacher_reaction_yes_count=("reaction_yes", "sum"),
        compliant_yes_count=("compliant_yes", "sum"),
        remarks_until_stop=("remarks_until_stop", "sum"),
    )

    g["C1"] = g["teacher_reaction_yes_count"] / g["violations_count"] * 100
    g["C2"] = g["compliant_yes_count"] / g["teacher_reaction_yes_count"] * 100
    g["C3"] = g["compliant_yes_count"] / g["remarks_until_stop"] * 100
    g["index"] = g["C1"] * g["C2"] * g["C3"] / 10000
    return g.sort_values("index", ascending=False)


# ── Реакції вчителів ─────────────────────────────────────────────────────
def stop_rate_by_student(df: pd.DataFrame) -> pd.DataFrame:
    """Ефективність реакцій вчителів за учнями: % випадків, коли учень припинив."""
    return (
        df.assign(stopped=(df["is_compliant"] == YES).astype(int))
          .pivot_table(index="student_name", columns="reaction_type",
                       values="stopped", aggfunc="mean") * 100
    )


# ── Графіки ──────────────────────────────────────────────────────────────
def stacked(table: pd.DataFrame, title: str, legend: str, colors: dict, horizontal=True) -> go.Figure:
    table = table.loc[table.sum(axis=1).sort_values(ascending=horizontal).index]
    fig = go.Figure()
    for col in table.columns:
        v = table[col]
        kw = dict(y=table.index, x=v, orientation="h") if horizontal else dict(x=table.index, y=v)
        fig.add_bar(name=col, text=v.where(v > 0), textposition="inside", insidetextanchor="middle",
                    marker_color=colors[col], **kw)
    fig.update_layout(barmode="stack", title=title, legend_title_text=legend, template="plotly_white")
    fig.update_yaxes(automargin=True)
    fig.update_xaxes(automargin=True)
    return fig


def efficiency_fig(eff: pd.DataFrame, title: str, index_title: str) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, row_heights=[0.6, 0.4], vertical_spacing=0.18,
                        subplot_titles=(title, index_title))
    labels = {"C1": "C1: вчитель відреагував", "C2": "C2: учень послухався",
              "C3": "C3: точність зауважень"}
    colors = {"C1": "#3B8AD9", "C2": "#1A9875", "C3": "#F1A12A"}
    for c in ["C1", "C2", "C3"]:
        fig.add_bar(x=eff.index, y=eff[c], name=labels[c], marker_color=colors[c],
                    text=eff[c].map("{:.1f}%".format), textfont_size=9, row=1, col=1)
    fig.add_bar(x=eff.index, y=eff["index"], marker_color="#1A9875", showlegend=False,
                text=eff["index"].map("{:.1f}%".format), textfont_size=11, row=2, col=1)
    fig.update_traces(textposition="outside", textangle=0, cliponaxis=False)
    fig.update_yaxes(range=[0, 110], row=1, col=1)
    fig.update_yaxes(range=[0, max(eff["index"].max() * 1.2, 10)], row=2, col=1)
    fig.update_layout(barmode="group", height=850, template="plotly_white")
    return fig


SUBJECT_ORDER = ["Історія", "Географія", "Зарубіжна література", "Математика",
                 "Українська література", "Українська мова"]


def violations_vs_remarks_fig(vr: pd.DataFrame, colors: dict) -> go.Figure:
    """Для кожного учня два стовпчики — порушення і зауваження, розбиті за предметами."""
    totals = vr.groupby("student_name")[["violations", "remarks"]].sum().sum(axis=1)
    students = totals.sort_values(ascending=False).index
    fig = go.Figure()
    for subject in SUBJECT_ORDER:
        x_student, x_kind, y = [], [], []
        for st in students:
            row = vr.loc[(st, subject)] if (st, subject) in vr.index else None
            for kind, col in [("Порушення", "violations"), ("Зауваження", "remarks")]:
                x_student.append(st)
                x_kind.append(kind)
                y.append(0 if row is None else row[col])
        y = pd.Series(y)
        fig.add_bar(x=[x_student, x_kind], y=y, name=subject, text=y.where(y > 0),
                    marker_color=colors[subject])
    fig.update_layout(barmode="stack", template="plotly_white", height=750, width=950,
                      title="Порівняння кількості порушень з кількістю зауважень по учням в розрізі предметів",
                      legend_title_text="Предмет", legend_traceorder="normal",
                      legend=dict(x=0.68, y=1, xanchor="left", yanchor="top", bgcolor="rgba(255,255,255,0.8)"), xaxis_title="Учні",
                      yaxis_title="Кількість порушень/зауважень")
    fig.update_xaxes(automargin=True, tickangle=90, tickfont_size=11)
    return fig


HEADER_COLOR = "#16324F"

# Таблиці — HTML (pandas Styler): текст рівно по центру по горизонталі й вертикалі
TABLE_STYLES = [
    {"selector": "", "props": "border-collapse: collapse; font-family: Arial, sans-serif; font-size: 14px;"},
    {"selector": "caption", "props": "caption-side: top; font-size: 18px; color: #2A3F5F; "
                                     "text-align: left; padding-bottom: 12px;"},
    {"selector": "th", "props": f"background-color: {HEADER_COLOR}; color: white; font-weight: bold; "
                                "text-align: center; vertical-align: middle; padding: 10px 12px;"},
    {"selector": "td", "props": "text-align: center; vertical-align: middle; padding: 10px 12px; "
                                "border-bottom: 1px solid white; white-space: nowrap; color: #2A3F5F;"},
]


def reactions_table(df: pd.DataFrame, subject_order=None):
    """Таблиця: кількість і % кожного типу реакції в межах предмета, фон — інтенсивність %."""
    n = pd.crosstab(df["subject"], df["reaction_type"])
    pct = pd.crosstab(df["subject"], df["reaction_type"], normalize="index") * 100
    if subject_order:
        n, pct = n.loc[subject_order], pct.loc[subject_order]
    text = n.astype(str) + " (" + pct.round(2).map("{:.2f}%".format) + ")"
    shade = pct.map(lambda v: f"background-color: rgba(74, 144, 226, {0.08 + 0.6 * v / 100:.2f})")

    text.columns = [c.capitalize() for c in text.columns]
    shade.columns = text.columns
    table = text.rename_axis(None).reset_index().rename(columns={"index": "Предмет"})
    css = shade.reset_index(drop=True)
    css.insert(0, "Предмет", "background-color: #EEF3F8")
    return (table.style.hide(axis="index")
            .apply(lambda _: css, axis=None)
            .set_table_styles(TABLE_STYLES)
            .set_caption("Структура педагогічного реагування на порушення у розрізі предметів"))


def stop_rate_table(df: pd.DataFrame):
    """Таблиця: % випадків, коли учень припинив, для кожної пари учень × тип реакції."""
    rate = stop_rate_by_student(df)
    text = rate.apply(lambda col: col.map(lambda v: "—" if pd.isna(v) else f"{v:.2f}%"))
    text.columns = [c.capitalize() for c in text.columns]
    table = text.rename_axis(None).reset_index().rename(columns={"index": "Учень"})
    return (table.style.hide(axis="index")
            .set_table_styles(TABLE_STYLES + [
                {"selector": "td", "props": "background-color: #F8F9FA;"},
                {"selector": "td.col0", "props": "text-align: left; font-weight: bold; background-color: #EEF3F8;"},
            ])
            .set_caption("Ефективність реакцій вчителів за учнями"))


def main():
    df = load(SOURCE)
    r = describe(df)

    print(f"Порушень: {len(df)}")
    print(f"Пояснення матеріалу + виконання завдань: {r['share_two_stages']:.0f}%")
    print(f"Троє учнів: {r['share_top3']:.0f}% порушень\n{r['top3_students']}")

    type_colors = dict(zip(sorted(r["types"].index), PALETTE))
    subject_colors = dict(zip(SUBJECT_ORDER, PALETTE))

    px.pie(names=r["types"].index, values=r["types"].values, hole=0.2, color=r["types"].index,
           color_discrete_map=type_colors, title="Розподіл порушень за типами").show()

    pct = r["stage_subject_pct"]
    n = r["stage_subject_n"]
    heat = px.imshow(pct.round(0), color_continuous_scale="Oranges", aspect="auto",
                     title="Розподіл порушень за етапами уроку та предметами")
    heat.update_traces(text=pct.round(0).astype(int).astype(str) + "%<br>(n=" + n.astype(str) + ")",
                       texttemplate="%{text}", textfont_size=11)
    heat.update_layout(height=600)
    heat.show()

    stacked(r["student_type"], "Розподіл типів порушень в розрізі учнів", "Тип порушення", type_colors).show()
    stacked(r["student_subject"], "Розподіл кількості порушень учнів в розрізі уроків", "Предмет",
            subject_colors).show()
    stacked(r["subject_type"], "Розподіл типів порушень в розрізі предметів", "Тип порушення", type_colors,
            horizontal=False).show()
    violations_vs_remarks_fig(r["violations_vs_remarks"], subject_colors).show()

    for by, title, index_title in [
        ("subject", "Три компоненти ефективності по предметах", "Індекс якості управління класом"),
        ("student_name", "Три компоненти ефективності по учням", "Комплексна ефективність взаємодії по учням"),
        ("violation_type", "Три компоненти ефективності за типами порушень", "Комплексна ефективність за типами порушень"),
    ]:
        eff = efficiency(df, by)
        if by == "violation_type":
            eff = eff.drop(index="вживання їжі")  # 1 випадок
        print(f"\n{title}:\n{eff[['C1', 'C2', 'C3', 'index']].round(1)}")
        efficiency_fig(eff, title, index_title).show()

    display(reactions_table(df, SUBJECT_ORDER))
    display(stop_rate_table(df))


if __name__ == "__main__":
    main()
