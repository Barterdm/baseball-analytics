import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# --- Paths ---
BASE_DIR = "/workspaces/baseball-analytics"
QUADRANT_PNG = os.path.join(BASE_DIR, "hof_value_quadrant_16x9.png")
AGE_CURVE_PNG = os.path.join(BASE_DIR, "age_curve_impact_16x9.png")
OUTPUT_PPTX = os.path.join(BASE_DIR, "mlb_front_office_pitch.pptx")

# --- Color Palette (MLB Executive Navy / Slate / Emerald) ---
NAVY = RGBColor(15, 23, 42)        # #0F172A
SLATE_DARK = RGBColor(30, 41, 59)  # #1E293B
SLATE_MUTED = RGBColor(71, 85, 105)# #475569
LIGHT_BG = RGBColor(248, 250, 252) # #F8FAFC
CARD_BORDER = RGBColor(203, 213, 225) # #CBD5E1
BLUE_ACCENT = RGBColor(37, 99, 235)   # #2563EB
GREEN_ACCENT = RGBColor(5, 150, 105)  # #059669
AMBER_ACCENT = RGBColor(217, 119, 6)  # #D97706
WHITE = RGBColor(255, 255, 255)


def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_notes(slide, text: str):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def add_header(slide, title: str, kicker: str, slide_num: int):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE_ACCENT
    bar.line.fill.background()

    # Kicker
    tb_k = slide.shapes.add_textbox(Inches(0.65), Inches(0.22), Inches(10.5), Inches(0.3))
    tf_k = tb_k.text_frame
    tf_k.word_wrap = True
    p_k = tf_k.paragraphs[0]
    r_k = p_k.add_run()
    r_k.text = kicker.upper()
    r_k.font.size = Pt(10.5)
    r_k.font.bold = True
    r_k.font.color.rgb = BLUE_ACCENT

    # Main Slide Title
    tb_t = slide.shapes.add_textbox(Inches(0.65), Inches(0.48), Inches(11.8), Inches(0.6))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    p_t = tf_t.paragraphs[0]
    r_t = p_t.add_run()
    r_t.text = title
    r_t.font.size = Pt(24)
    r_t.font.bold = True
    r_t.font.color.rgb = NAVY

    # Divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.12), Inches(12.03), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = CARD_BORDER
    line.line.fill.background()

    # Footer
    tb_f = slide.shapes.add_textbox(Inches(0.65), Inches(7.12), Inches(12.03), Inches(0.28))
    tf_f = tb_f.text_frame
    p_f = tf_f.paragraphs[0]
    r_f = p_f.add_run()
    r_f.text = f"2026 MLB Baseball Operations Analytics  |  Neon PostgreSQL Valuation Pipeline          Slide {slide_num} of 6"
    r_f.font.size = Pt(9.5)
    r_f.font.color.rgb = SLATE_MUTED


def add_card(slide, left, top, width, height, heading: str, bullets: list, accent_color=BLUE_ACCENT, font_size=13.5):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1.25)

    # Top accent strip inside card
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left + Inches(0.15), top + Inches(0.14), Inches(0.55), Inches(0.06))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent_color
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.26), width - Inches(0.4), height - Inches(0.36))
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(8)
    r0 = p0.add_run()
    r0.text = heading
    r0.font.size = Pt(15.5)
    r0.font.bold = True
    r0.font.color.rgb = NAVY

    for b_lead, b_body in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(7)
        p.line_spacing = 1.18
        r_b = p.add_run()
        r_b.text = f"• {b_lead}: " if b_lead else "• "
        r_b.font.size = Pt(font_size)
        r_b.font.bold = True
        r_b.font.color.rgb = SLATE_DARK

        r_t = p.add_run()
        r_t.text = b_body
        r_t.font.size = Pt(font_size)
        r_t.font.color.rgb = SLATE_MUTED


def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Title & Front-Office Problem Statement
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, NAVY)

    # Left vertical accent bar
    vbar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.75), Inches(1.15), Inches(0.1), Inches(2.55))
    vbar.fill.solid()
    vbar.fill.fore_color.rgb = GREEN_ACCENT
    vbar.line.fill.background()

    tb1 = s1.shapes.add_textbox(Inches(1.05), Inches(1.1), Inches(11.3), Inches(2.7))
    tf1 = tb1.text_frame
    tf1.word_wrap = True

    p_tag = tf1.paragraphs[0]
    p_tag.space_after = Pt(10)
    r_tag = p_tag.add_run()
    r_tag.text = "BASEBALL OPERATIONS & R&D BRIEFING  |  2026 SEASON"
    r_tag.font.size = Pt(12)
    r_tag.font.bold = True
    r_tag.font.color.rgb = GREEN_ACCENT

    p_title = tf1.add_paragraph()
    p_title.space_after = Pt(12)
    r_title = p_title.add_run()
    r_title.text = "Unlocking Roster Surplus: Position-Neutral Talent Valuation & Age-Curve Forecasting"
    r_title.font.size = Pt(32)
    r_title.font.bold = True
    r_title.font.color.rgb = WHITE

    p_sub = tf1.add_paragraph()
    r_sub = p_sub.add_run()
    r_sub.text = "Automated 2026 MLB Player Efficiency Pipeline for Trade Targeting & Arbitration Strategy"
    r_sub.font.size = Pt(16.5)
    r_sub.font.color.rgb = RGBColor(148, 163, 184)

    # 3 bottom cards on Title Slide
    s1_cards = [
        ("The Challenge", "Raw box-score metrics overvalue bat-first corners (1B, DH) and mask high-surplus talent at premium defensive spots (C, SS, 2B, CF).", AMBER_ACCENT),
        ("The Opportunity", "With wide payroll disparities across clubs and cap/floor proposals ahead, isolating arbitration and pre-arb players beating market rates creates a clear edge.", BLUE_ACCENT),
        ("The Solution", "An automated pipeline scoring every active MLB player on Position-Neutral Talent Pace, Cohort Payroll Surplus ($K), and Age-Adjusted Durability.", GREEN_ACCENT),
    ]
    for idx, (c_title, c_desc, col) in enumerate(s1_cards):
        left = Inches(0.75 + idx * 4.02)
        box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, Inches(4.25), Inches(3.8), Inches(2.35))
        box.adjustments[0] = 0.04
        box.fill.solid()
        box.fill.fore_color.rgb = SLATE_DARK
        box.line.color.rgb = col
        box.line.width = Pt(1.5)

        tbc = s1.shapes.add_textbox(left + Inches(0.22), Inches(4.45), Inches(3.36), Inches(1.95))
        tfc = tbc.text_frame
        tfc.word_wrap = True
        pc0 = tfc.paragraphs[0]
        pc0.space_after = Pt(8)
        rc0 = pc0.add_run()
        rc0.text = c_title
        rc0.font.size = Pt(16)
        rc0.font.bold = True
        rc0.font.color.rgb = WHITE

        pc1 = tfc.add_paragraph()
        pc1.line_spacing = 1.2
        rc1 = pc1.add_run()
        rc1.text = c_desc
        rc1.font.size = Pt(13)
        rc1.font.color.rgb = RGBColor(203, 213, 225)

    add_notes(s1, """
Good morning. Every front office is solving the same optimization problem: how to acquire top-tier on-field production without paying top-of-market free-agent premiums. Traditional scouting and basic rate stats naturally gravitate toward slugging first basemen and corner outfielders, while underpricing up-the-middle defenders and controllable arbitration players. Today, I'm walking through an automated valuation pipeline we built on 2026 MLB data that isolates true market inefficiencies across all 11 positions—and layers in an MLB aging curve to separate sustainable multi-year assets from short-term decline risks.
    """)

    # =========================================================================
    # SLIDE 2: Automated Data Architecture & Hygiene
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s2, LIGHT_BG)
    add_header(s2, "Zero-Maintenance Data Pipeline: From Raw Box Scores to Actionable Views", "Data Engineering & Hygiene", 2)

    # 4-Step Flow Diagram across top half
    steps = [
        ("1. Multi-Source Ingestion", "Baseball Reference 2026 stats, ESPN/Spotrac salaries, & Chadwick historical CSVs", BLUE_ACCENT),
        ("2. 3-Tier Position Resolver", "Fielding logs -> Batting Pos summary -> Career Fielding.csv (eliminates fake DHs)", GREEN_ACCENT),
        ("3. Cohort Benchmarking", "Splits Pre-Arb (<= $850K) vs. Arb/FA (> $850K) via continuous medians", AMBER_ACCENT),
        ("4. Neon SQL & Automation", "Weekly Monday GitHub Actions sync into Neon PostgreSQL views & live app", NAVY),
    ]
    for i, (st_title, st_desc, st_col) in enumerate(steps):
        left = Inches(0.65 + i * 3.08)
        shp = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, Inches(1.38), Inches(2.82), Inches(1.75))
        shp.adjustments[0] = 0.05
        shp.fill.solid()
        shp.fill.fore_color.rgb = st_col
        shp.line.fill.background()

        tb = s2.shapes.add_textbox(left + Inches(0.16), Inches(1.52), Inches(2.5), Inches(1.48))
        tf = tb.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        p0.space_after = Pt(6)
        r0 = p0.add_run()
        r0.text = st_title
        r0.font.size = Pt(13.5)
        r0.font.bold = True
        r0.font.color.rgb = WHITE

        p1 = tf.add_paragraph()
        p1.line_spacing = 1.15
        r1 = p1.add_run()
        r1.text = st_desc
        r1.font.size = Pt(11.5)
        r1.font.color.rgb = RGBColor(241, 245, 249)

        if i < 3:
            arr = s2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, left + Inches(2.86), Inches(2.12), Inches(0.18), Inches(0.26))
            arr.fill.solid()
            arr.fill.fore_color.rgb = SLATE_MUTED
            arr.line.fill.background()

    # Two detailed cards below flow
    add_card(
        s2, Inches(0.65), Inches(3.42), Inches(5.88), Inches(3.45),
        "Data Sources & Update Cadence",
        [
            ("2026 Performance", "Baseball Reference batting & pitching tables via pybaseball (updated daily overnight)."),
            ("2026 Active Payrolls", "ESPN MLB salary tables with Spotrac fallback joined on normalized player names."),
            ("Historical Baselines", "Chadwick Bureau Lahman tables (People, Batting, Pitching, Fielding, HallOfFame) for career_g and 95% HOF thresholds."),
            ("Scheduled Sync", "GitHub Actions workflow runs every Monday at 11:00 UTC into Neon PostgreSQL."),
        ],
        accent_color=BLUE_ACCENT,
        font_size=12.5,
    )

    add_card(
        s2, Inches(6.80), Inches(3.42), Inches(5.88), Inches(3.45),
        "Front-Office Data Hygiene Guardrails",
        [
            ("3-Tier Position Resolution", "Prevents unmapped fielders from defaulting to DH (0.0 defense), restoring true positional credit across C, 1B, 2B, 3B, SS, LF, CF, and RF."),
            ("Contract Tier Segmentation", "Separates controllable pre-arbitration contracts (<= $850K, above 2026's $780K minimum) from arbitration & FA veterans (> $850K)."),
            ("Continuous Cohort Medians", "Uses PERCENTILE_CONT(0.5) per role (field_player, starter, reliever) so minimum-salary rookies never distort veteran market prices."),
        ],
        accent_color=GREEN_ACCENT,
        font_size=12.5,
    )

    add_notes(s2, """
Before trusting any valuation model in a trade or arbitration room, the underlying data hygiene has to be airtight. Our ingestion script pulls 2026 performance logs, active payrolls, and career game totals every Monday morning via GitHub Actions into Neon PostgreSQL. Two details make the data clean for Baseball Ops: first, a three-tier position resolver ensures catchers, shortstops, and center fielders aren't misbucketed as designated hitters; second, we benchmark every player's salary against the continuous median of elite players in their specific cohort—field players, starters, or relievers—so minimum-salary rookies never distort veteran market rates.
    """)

    # =========================================================================
    # SLIDE 3: Methodology — Position-Neutral Talent vs. Market Surplus
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s3, LIGHT_BG)
    add_header(s3, "Two-Axis Valuation: Measuring Talent Rate Against Payroll Cost", "Valuation Methodology", 3)

    add_card(
        s3, Inches(0.65), Inches(1.38), Inches(7.15), Inches(5.48),
        "Core Formulas & Composite Bargain Index",
        [
            ("Position-Neutral Talent (hof_score)", "Logistic regression trained on inducted Hall of Famers (~top 1.5% of MLB history), weighting offensive rate alongside defensive difficulty. 0.0 marks the 95% HOF pace threshold."),
            ("Cohort Payroll Surplus (salary_surplus_k)", "Cohort Median (+) Salary minus Player Salary ($K). Positive values indicate payroll savings below market rate; negative values indicate top-of-market premiums."),
            ("Composite Bargain Index (0–100 Scale)", "Normalizes both metrics into cohort percentiles (PERCENT_RANK), blending 65% Performance + 35% Market Surplus so cheap bench depth cannot outrank frontline contributors."),
            ("Workload Qualification Floors", "Requires 2+ seasons for Arb/FA (300 field G / 120 RP G / 60 SP G) and 200+ field G for pre-arb breakouts."),
        ],
        accent_color=BLUE_ACCENT,
        font_size=13,
    )

    # Right-side Positional Difficulty Table Card
    pos_card = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.05), Inches(1.38), Inches(4.63), Inches(5.48))
    pos_card.adjustments[0] = 0.03
    pos_card.fill.solid()
    pos_card.fill.fore_color.rgb = WHITE
    pos_card.line.color.rgb = CARD_BORDER
    pos_card.line.width = Pt(1.25)

    tb_p = s3.shapes.add_textbox(Inches(8.25), Inches(1.55), Inches(4.23), Inches(0.5))
    tf_p = tb_p.text_frame
    p_h = tf_p.paragraphs[0]
    r_h = p_h.add_run()
    r_h.text = "Positional Defensive Multipliers"
    r_h.font.size = Pt(15.5)
    r_h.font.bold = True
    r_h.font.color.rgb = NAVY

    pos_rows = [
        ("C (Catcher)", "1.00", "Highest scarcity & framing/game-calling load"),
        ("SS (Shortstop)", "0.90", "Premier up-the-middle range & arm demand"),
        ("CF / 2B", "0.75", "High-coverage up-the-middle defenders"),
        ("3B (Third Base)", "0.60", "Hot-corner reaction & throwing premium"),
        ("OF / RF / LF", "0.30–0.45", "Corner outfield range & arm tiers"),
        ("1B (First Base)", "0.10", "Bat-driven corner position"),
        ("DH (Designated Hitter)", "0.00", "Zero defensive credit; 100% offensive bar"),
    ]
    tbl_shape = s3.shapes.add_table(len(pos_rows) + 1, 3, Inches(8.22), Inches(2.12), Inches(4.28), Inches(4.45))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(1.45)
    tbl.columns[1].width = Inches(0.85)
    tbl.columns[2].width = Inches(1.98)

    headers = ["Position", "Weight", "Scouting Rationale"]
    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c_idx == 1 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h_text
        r.font.size = Pt(10.5)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for r_idx, (pos_n, wt, rat) in enumerate(pos_rows, start=1):
        bg_c = LIGHT_BG if r_idx % 2 == 0 else WHITE
        for c_idx, val in enumerate([pos_n, wt, rat]):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx == 1 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.size = Pt(10)
            r.font.bold = (c_idx <= 1)
            r.font.color.rgb = BLUE_ACCENT if c_idx == 1 else SLATE_DARK

    add_notes(s3, """
Our valuation engine scores every player on two independent axes. On the talent axis, we anchor against a 95% Hall of Fame pace baseline adjusted for defensive difficulty—meaning an everyday catcher or shortstop receives full credit for defensive scarcity, whereas a DH must carry the entire load with the bat. On the financial axis, we calculate payroll surplus in thousands of dollars relative to that cohort's median '+' salary. By blending 65% performance percentile with 35% surplus percentile, we surface true frontline bargains rather than minimum-salary depth pieces.
    """)

    # =========================================================================
    # SLIDE 4: Finding Today's Market Inefficiencies (4-Quadrant PNG)
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s4, LIGHT_BG)
    add_header(s4, "2026 Market Map: Isolating Top-Right Quadrant Bargains", "Current Market Inefficiency", 4)

    if os.path.exists(QUADRANT_PNG):
        s4.shapes.add_picture(QUADRANT_PNG, Inches(0.65), Inches(1.28), width=Inches(8.55))
    else:
        ph = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(1.35), Inches(8.55), Inches(5.3))
        ph.fill.solid()
        ph.fill.fore_color.rgb = WHITE
        ph.line.color.rgb = BLUE_ACCENT
        tf_ph = ph.text_frame
        tf_ph.paragraphs[0].text = "Run export_slide_chart.py to embed hof_value_quadrant_16x9.png here"

    add_card(
        s4, Inches(9.40), Inches(1.32), Inches(3.28), Inches(5.55),
        "Reading the 4 Quadrants",
        [
            ("Top-Right (Elite Bargains)", "hof_score >= 0 & surplus > 0. HOF-pace production below cohort median salary."),
            ("Bottom-Right (Market Stars)", "hof_score >= 0 & surplus <= 0. Elite output already paid full market premiums."),
            ("Top-Left (Value Depth)", "hof_score < 0 & surplus > 0. Near-HOF starters (-0.75 to 0.0) saving payroll."),
            ("Trade Desk Focus", "Filtering age <= 31 and salary > $850K isolates controllable arbitration targets across all 11 positions."),
        ],
        accent_color=GREEN_ACCENT,
        font_size=11.5,
    )

    add_notes(s4, """
When we plot every qualified arbitration and free-agent player across those two axes, four distinct roster archetypes emerge. The bottom-right quadrant holds your established superstars—they're producing at an elite rate, but you're paying $30 million to $70 million for it. Our trade desk and pro scouting focus lives in the upper-right quadrant: players clearing the 95% HOF trajectory line while saving $5 million to $15 million against the cohort median, alongside high-floor upper-left contributors at scarce spots like catcher and middle infield.
    """)

    # =========================================================================
    # SLIDE 5: Forward Durability — The MLB Age-Curve Multiplier
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s5, LIGHT_BG)
    add_header(s5, "Separating Sustainable Upside from Aging Decline Risks", "Forward Projection Layer", 5)

    if os.path.exists(AGE_CURVE_PNG):
        s5.shapes.add_picture(AGE_CURVE_PNG, Inches(0.65), Inches(1.28), width=Inches(8.55))
    else:
        ph5 = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(1.35), Inches(8.55), Inches(5.3))
        ph5.fill.solid()
        ph5.fill.fore_color.rgb = WHITE
        ph5.line.color.rgb = GREEN_ACCENT
        ph5.text_frame.paragraphs[0].text = "Run age_curve_report.py to embed age_curve_impact_16x9.png here"

    add_card(
        s5, Inches(9.40), Inches(1.32), Inches(3.28), Inches(5.55),
        "Age-Curve Multiplier Impact",
        [
            ("Preserves Raw Baseline", "Keeps hof_score untouched while adding age_adj_value_index and rank_shift."),
            ("Multiplier Schedule", "<=24: 1.12x | 25–26: 1.06x | 27–29: 1.00x | 30–31: 0.93x | 32–33: 0.85x | 34+: 0.75x."),
            ("Above Diagonal (Risers)", "Ages 23–26 breakouts gaining rank_shift—prime pre-arb extension targets."),
            ("Below Diagonal (Discounts)", "Ages 32+ veterans whose current surplus carries multi-year regression risk."),
        ],
        accent_color=AMBER_ACCENT,
        font_size=11.5,
    )

    add_notes(s5, """
A common pitfall in descriptive analytics is treating a 32-year-old veteran's past rate stats as a guarantee of the next three seasons. To protect multi-year contract decisions without losing our clean snapshot of today's market inefficiencies, we run a parallel age-curve report. Every player above the 45-degree diagonal gains positional rank when we factor in pre-peak ascent—highlighting young players worth locking into team-friendly extensions before their first arbitration jump. Players below the diagonal show where current surplus is heavily discounted by post-peak aging.
    """)

    # =========================================================================
    # SLIDE 6: Front-Office Applications & Roadmap
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s6, LIGHT_BG)
    add_header(s6, "Turning Analytics into Roster Decisions: Immediate Next Steps", "Execution & Roadmap", 6)

    add_card(
        s6, Inches(0.65), Inches(1.42), Inches(3.82), Inches(5.35),
        "1. Trade-Deadline Targeting",
        [
            ("Controllable Bargains", "Filter top-right quadrant Arb-1/2 players on non-contending clubs with negative net payroll surplus."),
            ("Positional Gap Filling", "Rank top 3–5 value plays across all 11 positions (C through RP) using blended performance + surplus."),
            ("Downside Protection", "Require positive or neutral rank_shift on the age curve for multi-year acquisitions."),
        ],
        accent_color=BLUE_ACCENT,
        font_size=12.5,
    )

    add_card(
        s6, Inches(4.75), Inches(1.42), Inches(3.82), Inches(5.35),
        "2. Arbitration & Extensions",
        [
            ("Pre-Arb Extension Buyouts", "Flag ages 23–26 players (career_g >= 200) surging above the age-curve diagonal before Arb-1 escalation."),
            ("Arbitration Comp Prep", "Benchmark offense_score, defense_score, and cohort_median_k by position during winter filings."),
            ("Self-Service Streamlit App", "Live interactive filtering by position, max age, and contract tier for scouts and analysts."),
        ],
        accent_color=GREEN_ACCENT,
        font_size=12.5,
    )

    add_card(
        s6, Inches(8.85), Inches(1.42), Inches(3.83), Inches(5.35),
        "3. Phase 2 Modeling Roadmap",
        [
            ("Park & Era Normalization", "Upgrade raw OPS and ERA inputs to park-adjusted OPS+ and ERA+ / FIP."),
            ("3-Year Rolling Weights", "Apply 50% / 30% / 20% recency weighting across recent seasons to dampen single-year BABIP spikes."),
            ("Historical Backtesting", "Validate 3-year forward accuracy across 2015–2024 Chadwick cohorts."),
        ],
        accent_color=AMBER_ACCENT,
        font_size=12.5,
    )

    add_notes(s6, """
To wrap up, this pipeline gives Baseball Operations an immediately usable decision tool across three workflows: shortlisting controllable trade targets at the deadline, benchmarking defensive and offensive value ahead of arbitration hearings, and identifying pre-arb extension candidates before their price escalates. Everything is live in our interactive Streamlit app for ad-hoc filtering by position and age. For Phase 2, we are ready to layer in park-normalized OPS+ and ERA+ inputs along with 3-year rolling weights to sharpen multi-year projections even further. I'd be glad to walk through any specific position group in the live dashboard.
    """)

    prs.save(OUTPUT_PPTX)
    print(f"Saved 6-slide widescreen PowerPoint deck to: {OUTPUT_PPTX}")


if __name__ == "__main__":
    build_deck()
