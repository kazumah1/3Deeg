# 3Deeg symposium poster

- **Google Slides copy** (editable, in Kazuma's Drive): https://docs.google.com/presentation/d/1-2j3OINM9UPvwVOuexPD6NoCe-Fi7kbVin-GAx0VtLs/edit . It was made by uploading the PPTX, then edited in place through the Slides API; `scripts/build_poster.py` mirrors that text. Treat the Slides copy as the master from now on.
- `3Deeg_symposium_poster.pptx`: the editable source. It is 38 × 48 in, the same aspect (0.79) as the CNTC template. It opens in PowerPoint, Keynote or Google Slides, and every box is a native shape or text box.
- `3Deeg_symposium_poster.pdf`: the print export, drawn from the same layout spec.
- `PROVENANCE.md`: every number on the poster, mapped to its line in `SYMPOSIUM_RESULTS.md`.

## Placeholder to fill in

The corresponding email is still a placeholder: set `EMAIL` at the top of `scripts/build_poster.py`. `AUTHORS` and `ACK` live in the same place.

## Rebuild

Lightweight plotting only. Run the commands one at a time, from the worktree root. The environment needs:

- `python-pptx`, `reportlab`, `matplotlib`, `scipy`, `pillow`
- macOS Arial and Times New Roman fonts

```bash
python poster/scripts/fig_charts.py poster/figs
```

```bash
python poster/scripts/fig_examples.py poster/figs
```

```bash
python poster/scripts/build_poster.py
```

- `fig_charts.py` takes no inputs. Its values are transcribed from `SYMPOSIUM_RESULTS.md`, with the line number noted next to each one.
- `fig_examples.py` reads the saved predictions in `~/3deeg-runs/lf3t` and `~/3deeg-runs/prim_eeg`. It takes about 30 s.
- `build_poster.py` prints where each section ends and warns if the content overflows the page.

The logos are cropped from the earlier CNTC poster PDF. If you edit the PPTX by hand, the PDF will not pick up the change: export the PDF again from PowerPoint, Keynote or Slides.
