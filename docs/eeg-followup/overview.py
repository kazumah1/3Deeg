"""Build the offline follow-up page from this project's evidence."""
import csv
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "benchmark"


def read(path):
    return json.loads(path.read_text())


def table(data):
    return "<div class='scroll'><table><thead><tr>" + "".join(f"<th>{html.escape(t)}</th>" for t in data[0]) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{html.escape(str(t))}</td>" for t in row) + "</tr>" for row in data[1:]) + "</tbody></table></div>"


def interval(value):
    return f"{value[0]:+.2f}% ({value[1]:+.2f} to {value[2]:+.2f})"


def shared_encoder_summary():
    path = BENCH / "encoder_comparison/paired/refit/refit-scores.json"
    if not path.exists():
        return ""
    scores = read(path)
    rows = [["Object panel", "Refit correct", "Archived decoder correct", "Surface gain over archived decoder (99% interval)"]]
    for panel, reference in [("original", 42), ("second", 40)]:
        metrics = scores[panel]["primary"]
        rows.append([panel.capitalize(), f"{metrics['correct']}/61", f"{reference}/61", interval(metrics["baseline"])])
    return ('<div class="section"><h2>Does a freshly trained EEG encoder improve the movie choice?</h2>'
            '<p>One encoder learned from ten viewers. We chose its checkpoint using separate validation objects, '
            'then asked it to match two EEG recordings to two movies of the same category. '
            'Both methods used the same movie edits, so their surface errors differ only when their assignments differ.</p>'
            + table(rows) + '<p>Positive gains favor the refit. '
            '<a href="../../benchmark/encoder_comparison/paired/refit/RESULTS.md">Read the controls and both point samples</a>.</p></div>')


def gallery_summary():
    represented = BENCH / "height_profiles/movies/gallery/joint_four/blend/one_target"
    omitted = BENCH / "held_category_gallery/surface/four_blend"
    pooled = read(represented / "results.json")["primary"]
    single = read(represented / "individual/results.json")["primary"]
    transfer = read(omitted / "results.json")["primary"]
    gallery = BENCH / "height_profiles/movies/gallery"
    paired = read(gallery / "results.json")["primary"]
    joint = read(represented.parent / "results.json")["primary"]
    access = table([
        ["EEG supplied per decision", "Evaluation objects", "Error reduction vs unchanged shape (99% interval)"],
        ["Both target queries in a two-movie assignment", "122", interval(paired["unchanged"])],
        ["All four target queries in a four-movie assignment", "244", interval(joint["unchanged"])],
        ["One target query with four candidate movies", "244", interval(pooled["unchanged"])],
    ])
    conditions = [
        ("Represented categories · 10 viewers · 244 objects", pooled["peer"]),
        ("Represented categories · 1 viewer at a time · 244 objects", single["peer"]),
        ("Omitted categories · 10 viewers · 40 objects", transfer["eeg_vs_peer"]),
    ]
    rows = []
    # All rows share one axis from -2% to +4%.
    for label, (estimate, lo, hi) in conditions:
        assert -2 <= lo <= estimate <= hi <= 4
        rows.append(f"""<div class="condition"><b>{label}</b>
        <div class="axis" aria-hidden="true"><i style="left:{(lo+2)/6*100}%;width:{(hi-lo)/6*100}%"></i>
        <em style="left:{(estimate+2)/6*100}%"></em></div>
        <span>{estimate:+.2f}% [{lo:+.2f}, {hi:+.2f}]</span></div>""")
    return f"""<section class="section"><h2>Does the recording belong to the right object?</h2>
    <p>Supply four movies of different objects in one category. Each movie proposes a change to a starting shape.
    A target’s EEG sets the weights used to blend those proposals. Then exchange the EEG with another target’s
    recording and measure both shapes against the original target mesh.</p>
    <p><strong>Surface error reduction with correct EEG.</strong> Each dot is the average gain. The line gives
    its 99% category interval. Values to the right of zero favor the correct recording.</p>
    <div class="estimate-chart">{''.join(rows)}
    <div class="ticks" aria-hidden="true"><span>−2%</span><span>0</span><span>+2%</span><span>+4%</span></div></div>
    <p>The single-viewer row averages the ten calibrated viewers’ losses. Each person contributed two recordings
    per object. The pooled rows use all twenty recordings per object. The omitted-category panel uses the same acquisition.</p>
    <p>On the represented panel, the pooled blend reduced error by {pooled["unchanged"][0]:.2f}% versus leaving
    the starting shape unchanged (99% interval {pooled["unchanged"][1]:.2f} to {pooled["unchanged"][2]:.2f}%).
    That comparison leaves the practical shape improvement uncertain.</p>
    <h3>When did EEG improve the starting shape?</h3>
    {access}
    <p>Each query pools ten calibrated viewers. The first two procedures use EEG from the other objects to
    constrain their assignments. Their gains over unchanged shape had positive lower bounds. The single-query
    procedure had an uncertain gain. Different methods and overlapping panels prevent a causal comparison of
    how many queries are needed. The paired test also left the advantage over a schedule rule with matched edit size uncertain.</p>
    <p><a href="SYMPOSIUM-CLAIM.md">Read the claim and its controls</a> ·
    <a href="four-movie-replay.zip">Download the score replay</a></p></section>"""


def paired_panel_summary():
    gallery = BENCH / "height_profiles/movies/gallery"
    identity = gallery / "influence/identity"
    results = read(identity / "results.json")
    panels = ["original", "second"]
    surface = [["How the edit was assigned", "Original 61 pairs", "Second 61 pairs"]]
    for label, key in [("EEG chose the movie", "deployed"), ("Recorded identity supplied", "linked")]:
        surface.append([label] + [interval(results["primary_" + panel][key]) for panel in panels])

    # Rank paired categories on the exact absolute-loss difference used by the audit.
    with (identity / "categories.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["sample"] == "primary"]
    ranks = {}
    for panel in panels:
        group = [r for r in rows if r["panel"] == panel]
        ranked = sorted(group, key=lambda r: float(r["base"]) - float(r["deployed"]), reverse=True)
        ranks[panel] = {r["category"]: i for i, r in enumerate(ranked, 1)}
    assert ranks["original"].keys() == ranks["second"].keys() and len(ranks["original"]) == 61
    dots = []
    for cat, first in ranks["original"].items():
        second = ranks["second"][cat]
        color = "#913d19" if min(first, second) <= 3 else "#346b70"
        name = html.escape(cat.split("_", 1)[1].replace("_", " "))
        dots.append(f'<circle cx="{51+4*(first-1)}" cy="{18+3*(second-1)}" r="3.1" fill="{color}"><title>{name}: original rank {first}, second rank {second}</title></circle>')
    plot = f"""<svg viewBox="0 0 350 240" style="width:100%;max-width:470px" role="img" aria-label="Category ranks across the two panels, with rank one at the upper left. The dots spread across the chart.">
    <path d="M51 18 V198 H291" fill="none" stroke="#637371"/><path d="M51 18 L291 198" stroke="#9aaba8" stroke-dasharray="3 4"/>
    {''.join(dots)}<g font-size="10" fill="#253d42"><text x="35" y="22">1</text><text x="28" y="199">61</text>
    <text x="48" y="214">1</text><text x="285" y="214">61</text><text x="120" y="231">Original pair rank</text>
    <text transform="translate(15 147) rotate(-90)">Second pair rank</text></g></svg>"""
    encoders = [["EEG representation", "Original pairs correct", "Second pairs correct", "Second-panel change in surface error vs reference"]]
    encoders.append(["Existing pooled decoder", "42/61", "40/61", "Reference"])
    for label, method in [("Temporal bins", "temporal"), ("Electrode covariance", "covariance"), ("Electrode power", "covariance/power")]:
        data = read(BENCH / "encoder_comparison/paired" / method / "results.json")
        first, second = [data[panel]["primary"] for panel in panels]
        gain, lower, upper = second["baseline"]
        encoders.append([label, f"{first['correct']}/61", f"{second['correct']}/61",
                         f"{-gain:+.2f}% ({-upper:+.2f} to {-lower:+.2f})"])
    return f"""<section class="section"><h2>What repeated on a second pair of objects?</h2>
    <p>In each category, two movies suggest opposite edits to a training-derived shape. Both EEG recordings help choose which movie belongs to which target. We kept each edit’s size fixed and repeated the comparison with the correct movie identity supplied.</p>
    <p><b>Reduction in surface error versus the unchanged category shape.</b> Positive values indicate closer surfaces. Parentheses give 99% category-bootstrap intervals.</p>{table(surface)}
    <p>The movie-linked edits improved mean surfaces on both panels when we supplied identity. EEG assignments had a clear average gain on the second panel. The difference in EEG gain between panels remained uncertain. The same ten viewers contributed to both.</p>
    <h3>One real decision: two airplanes</h3>
    <figure style="margin:0"><img style="width:100%" src="../../benchmark/height_profiles/movies/gallery/example/pair.png" alt="Two airplane stimulus frames and their target, category-average, EEG-assigned and exchanged surfaces, with measured errors below the predictions.">
    <figcaption>First category by ID on the second panel. The EEG assigned the movies correctly. Both edits brought the starting surface slightly closer to its target. The left column shows the first movie frame. All point clouds share a fixed display angle and scale. The error uses 3D distances.</figcaption></figure>
    <p><a href="../../benchmark/height_profiles/movies/gallery/walkthrough.html">Explore all 61 second-panel pairs and their controls</a></p>
    <h3>Did the best categories stay the best?</h3>{plot}
    <p>Each dot is one category with two different pairs. The diagonal shows where the ranks would agree. Orange marks the three largest gains on either panel. None of the three leaders repeated. Rank correlation was −0.10 (99% interval −0.43 to +0.26).</p>
    <h3>What happened when the EEG readout changed?</h3>{table(encoders)}
    <p>Positive error changes in this table mean worse surfaces. All three alternatives used the same 305 fitting objects, ten viewers and recording budget. Each was scored at the reference decoder’s edit sizes. Each panel has 61 paired decisions.</p>
    <p><a href="paired-encoder-comparison.zip">Download the paired scoring kit</a> · <a href="../../benchmark/height_profiles/movies/gallery/influence/identity/RESULTS.md">Identity control</a> · <a href="../../benchmark/height_profiles/movies/gallery/influence/transfer/RESULTS.md">Category rank analysis</a></p></section>"""


def build():
    influence = read(BENCH / "diffusion_swap/influence/results.json")
    pilot = read(BENCH / "mixed_primitive_pilot/results.json")
    both = influence["objects_beating_both_controls"]
    estimates = pilot["estimates"]["total"]
    bar_rows = []
    for key, label in [("swapped", "Correct EEG vs same-category swap"), ("medoid", "Correct EEG vs unchanged medoid")]:
        wins = influence[key]["target_win_counts_per_category"]
        segments = "".join(f"<span class='s{s}' style='flex:{wins[s]}'>{wins[s]}</span>" for s in ["2", "1", "0"])
        bar_rows.append(f"<p>{label}</p><div class='bar' aria-label='Both, one and neither target improved'>{segments}</div>")
    path = BENCH / "diffusion_replication/results.json"
    decisive = "<p>The training call has started. The locked decision requires the correct EEG to beat both controls on the second panel, with a positive lower 99% interval bound and a favorable direction on a disjoint sample of surface points.</p>"
    if path.exists():
        res = read(path)
        stage = "met" if res["decision"]["replication"] else "missed"
        decisive = f"<p><strong>The replication {stage} its two-control decision rule.</strong> The table shows the reduction in mean surface error and the 99% category interval. A positive number favors the first method.</p>"
        comparisons = [("EEG vs swapped EEG", "eeg_over_eeg_reversed"), ("EEG vs unchanged average", "eeg_over_average"), ("EEG vs schedule", "eeg_over_timing"), ("Movie vs unchanged average", "movie_over_average"), ("Movie vs reversed movie", "movie_over_movie_reversed")]
        rows = [["Comparison", "Second panel · primary points", "Second panel · disjoint points", "Original panel · primary points"]]
        for label, key in comparisons:
            rows.append([label, interval(res["new"]["primary"][key]), interval(res["new"]["second"][key]), interval(res["original"]["primary"][key])])
        decisive += table(rows) + "<p><a href='../../benchmark/diffusion_replication/README.md'>Full result and numerical replay</a></p>"
    optical = ""
    measurement = BENCH / "height_profiles/movies/results.json"
    if measurement.is_file():
        film = read(measurement)["new"]["primary"]
        controls = [("Unchanged category shape", "unchanged"), ("Swapped movie profiles", "swapped"),
                    ("Whole width and height alone", "global"), ("Existing fused visual model", "fusion")]
        optical = """<div class="section"><h2>Can measured widths guide a shape edit?</h2><p>Knowing the true mesh widths at four heights improved development surface error by 1.82% beyond using overall widths. To test whether the camera supplies that extra information, we measured the silhouette in ten frames per object.</p><figure><img src="../../benchmark/height_profiles/movies/example.jpg" style="max-width:100%" alt="Three frames of a training airplane. Horizontal lines mark the four band widths."><figcaption>One training airplane at three positions in the filmed orbit.</figcaption></figure><p>On the second object panel, positive values below favor using local widths from the movie.</p>"""
        optical += table([["Comparison", "Error reduction (99% category interval)"]] +
                         [[label, interval(film[key])] for label, key in controls])
        optical += '<p><a href="../../benchmark/height_profiles/movies/PROTOCOL.md">Protocol and interpretation</a></p></div>'
    direct = read(BENCH / "height_profiles/direct_eeg/results.json")
    optical += '<div class="section"><h2>Can EEG predict the widths directly?</h2><p>On 305 development objects, predict which sibling is wider at each of four heights along two axes. Entire categories were withheld from fitting. Both inputs drive the same shape editor.</p>'
    optical += table([["Input", "Correct width direction (99% interval)"]] +
                     [[name, f"{v[0]:.1%} ({v[1]:.1%} to {v[2]:.1%})"] for name, v in
                      [("Movie", direct["movie_sign"]), ("EEG", direct["eeg_sign"]), ("Recording order", direct["schedule_sign"])]])
    optical += '<p><a href="../../benchmark/height_profiles/direct_eeg/RESULTS.md">Surface outcomes and limitations</a></p></div>'
    transfer = read(BENCH / "held_category_gallery/surface/results.json")["primary"]
    optical += '<div class="section"><h2>Which part transfers to omitted categories?</h2><p>For the same 42 objects, the decoder starts from a known category shape and applies the same width edit. Only the source of its measurements or choices changes.</p>'
    optical += table([["Input", "Surface gain over unchanged (99% interval)"]] +
                     [[name, interval(transfer[key])] for name, key in [
                         ("True mesh widths", "geometry_vs_unchanged"), ("Movie measurements", "movie_vs_unchanged"),
                         ("EEG selecting a movie edit", "eeg_vs_unchanged")]])
    optical += '<p><a href="../../benchmark/held_category_gallery/surface/RESULTS.md">Category transfer experiment</a></p></div>'
    orbit_path = BENCH / "orbit_variation/dense/results.json"
    if orbit_path.is_file():
        orbit = read(orbit_path)
        optical += '<div class="section"><h2>How many movie frames give a stable width ranking?</h2><p>Measure how much each object’s projected width relative to its height varies across the movie. Compare two interleaved samples of the same movie and count how often both rank a same-category pair in the same order.</p>'
        optical += table([["Development objects", "Pairs", "Five frames per grid", "Twenty frames per grid"]] +
                         [[label, orbit[key]["pairs"], f'{orbit[key]["sparse"][0]:.1%}', f'{orbit[key]["dense"][0]:.1%}']
                          for label, key in [("All objects", "all"), ("Excluding all pilot objects", "outside")]])
        transfer_scores = read(orbit_path.with_name("transfer-results.json"))
        optical += f"<p>On 61 separate object pairs, the two dense grids agreed {transfer_scores['stability'][0]:.1%} of the time. A single stimulus frame predicted {transfer_scores['first_view'][0]:.1%} of rankings; EEG during rotation predicted {transfer_scores['dynamic'][0]:.1%}.</p>"
        optical += '<p><a href="../../benchmark/orbit_variation/dense/RESULTS.md">Dense-frame audit and object-disjoint test</a></p></div>' 
    metric_audit = read(BENCH / "height_profiles/movies/gallery/coverage/results.json")["primary"]
    optical += '<div class="section"><h2>Do paired EEG edits bring surfaces closer?</h2><p>Two supplied movies define possible edits. Paired EEG sets the direction and strength. The table measures ordinary distance between points on the proposed and target surfaces.</p>'
    optical += table([["Control", "Distance reduction (99% interval)"]] +
                     [[label, interval(metric_audit[key]["distance"])] for label, key in [
                         ("Unchanged shape", "unchanged"), ("Reversed EEG", "reversed"),
                         ("Calibrated recording order", "timing"), ("Recording order with EEG edit size", "timing_sign_eeg_size")]])
    optical += '<p><a href="../../benchmark/height_profiles/movies/gallery/coverage/RESULTS.md">Surface coverage and the stricter timing comparison</a></p></div>'
    gallery_path = BENCH / "height_profiles/movies/gallery/checked-results.json"
    if gallery_path.is_file():
        measures = read(gallery_path)["primary"]
        optical += '<div class="section"><h2>Can EEG select the better candidate edit?</h2><p>Here the decoder receives both candidate movies. EEG chooses their assignment and sets the edit size. Across the second panel, 40 of 61 assignments were correct. The final row tests whether the presentation schedule can choose the direction when given the same edit size as EEG.</p>'
        optical += table([["Comparison", "EEG error reduction (99% interval)"]] +
                         [[label, interval(measures[k])] for label,k in [
                             ("Unchanged shape","unchanged"),("Swapped EEG","reversed"),("Calibrated schedule","timing"),
                             ("Hard EEG assignment","hard"),("Schedule direction at matched size","timing_sign_eeg_size")]])
        optical += '<p><a href="../../benchmark/height_profiles/movies/gallery/PROTOCOL.md">Candidate access, registered test and additional control</a></p></div>'
    hull = BENCH / "height_profiles/visual_hull/movies"
    if (hull / "tilted/results.json").is_file():
        tilted = read(hull / "tilted/results.json")
        optical += '<div class="section"><h2>Can the movie alone supply a usable 3D surface?</h2><p>Each of ten outlines limits where the surface could be. We kept the volume supported by at least nine views when possible. A 13-movie diagnostic favored a tilted camera. We then tested that fixed tilt on all 305 development movies, including the diagnostic movies.</p>'
        optical += '<figure><img style="width:100%;max-width:640px" src="../../benchmark/height_profiles/visual_hull/movies/alignment/example.png" alt="Ten airplane views with movie and mesh silhouettes superimposed at two elevations"><figcaption>Airplane across ten frames. Green shows the movie alone, magenta the mesh projection alone and white their overlap. Top row assumes a level camera. Bottom row assumes a 30° tilt. This illustration uses the known mesh.</figcaption></figure>'
        optical += table([["Comparator", "Tilted reconstruction error reduction (99% interval)"]] +
                         [[label, interval(tilted[key])] for label, key in [
                             ("Level camera", "common_vs_level_all"),
                             ("Swapped movie from the same category", "common_vs_swapped"),
                             ("Category-average shape", "common_vs_prior")]])
        optical += '<p>Positive values mean a closer surface. The category-average comparison determines whether the movie reconstruction adds value beyond knowing the category. <a href="../../benchmark/height_profiles/visual_hull/movies/tilted/RESULTS.md">Read the decision and sensitivity check</a>.</p></div>'
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Does the right EEG improve the 3D shape?</title>
<style>body{{font:17px/1.55 system-ui,sans-serif;color:#182d32;background:#f6f8f6;margin:0}}main{{max-width:920px;margin:auto;padding:3rem 1.3rem 5rem}}h1{{font:600 clamp(2.3rem,6vw,4.6rem)/1.04 Georgia,serif;max-width:15em;margin:.4em 0}}h2{{font:600 1.8rem/1.2 Georgia,serif;margin:2rem 0 .5rem}}.section{{border-top:1px solid #acc1bb;margin-top:2rem}}p{{max-width:77ch}}a{{color:#005f5a}}.bar{{width:100%;max-width:650px;display:flex;text-align:center;line-height:2;color:white;font-weight:650}}.s2{{background:#136e68}}.s1{{background:#456174}}.s0{{background:#635447}}.legend{{color:#42545a;font-size:.9rem}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;font-size:.92rem}}td,th{{border-bottom:1px solid #b9c8c5;text-align:left;padding:.6rem}}th{{background:#e1eae6}}.links a{{margin-right:1.2rem}}.condition{{margin:.8rem 0}}.condition b,.condition span{{display:block;font-size:.9rem}}.estimate-chart{{max-width:640px}}.axis{{position:relative;height:20px;background:linear-gradient(to right,transparent calc(33.333% - 1px),#666 33.333%,transparent calc(33.333% + 1px))}}.axis i{{position:absolute;top:9px;height:3px;background:#31706a}}.axis em{{position:absolute;top:4px;height:13px;width:13px;transform:translateX(-50%);background:#005f5a;border-radius:50%}}.ticks{{display:flex;justify-content:space-between;border-top:1px solid #777;font-size:.85rem}}</style><main>
<h1>Does the right EEG improve the 3D shape?</h1><p>Can EEG help return a shape closer to the particular object someone saw? We compare matched and exchanged recordings, then check whether either improves on a shape built from training examples.</p>
{paired_panel_summary()}
{shared_encoder_summary()}
{gallery_summary()}
<div class="section"><h2>The object-disjoint diffusion test</h2>{decisive}<p>305 fitting objects · 61 validation objects · 122 objects per evaluation panel · 10 calibrated viewers. Both panels contain categories represented in training. Earlier research used these same panels with other methods.</p></div>
<div class="section"><h2>Where the historical gain came from</h2><p>The correct EEG reduced mean error by 10.17% against swapped EEG. Only {both} of 144 objects beat both the swap and the unchanged representative training mesh.</p>
<p class="legend">Categories where both objects improved (teal), one improved (blue), or neither improved (brown). Each bar contains 72 categories.</p>{''.join(bar_rows)}
<p>Removing the seven largest contributors left a {influence['swapped']['drop_seven_reduction_pct']:.2f}% reduction against swapped EEG. <a href="../../benchmark/diffusion_swap/influence/README.md">See the historical audit</a>.</p></div>
<div class="section"><h2>What a more flexible primitive buys</h2><p>With access to the true mesh, two fitted parts may share a family or independently be boxes or ellipsoids. The extra choice reduced surface error by {estimates['reduction_pct']:.2f}% (99% interval {estimates['interval_99'][0]:.2f}% to {estimates['interval_99'][1]:.2f}%) on disjoint points. All 305 development objects were included. A held-out movie readout then missed both its controls when asked to predict which objects benefit from mixed parts. This gives little support for training an EEG family selector with this representation. <a href="../../benchmark/mixed_primitive_pilot/README.md">Read the pilot</a> and <a href="../../benchmark/mixed_primitive_pilot/movie_gate/README.md">movie follow-up</a>.</p></div>
{optical}
<div class="section"><h2>Does movie identification transfer to omitted categories?</h2><p>The frozen EEG readout correctly identified 23 of 42 targets across eleven categories omitted from fitting. Recording order alone identified 21. Giving each category equal weight, the EEG advantage was 6.8 percentage points (99% interval −6.8 to +25.0). This leaves transfer uncertain. <a href="../../benchmark/held_category_gallery/RESULTS.md">See the locked comparison</a>.</p></div>
<div class="section links"><h2>Follow the evidence</h2><a href="README.md">Research checkpoint</a><a href="DIFFUSION-LOCK.md">Frozen protocol</a><a href="LEARNING.md">Learning packet</a><a href="../../benchmark/symposium_claims/results.html">Earlier results</a></div></main></html>"""
    (HERE / "index.html").write_text(page)


if __name__ == "__main__":
    build()
