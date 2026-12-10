"""
gui.py - the window. All the real work happens in hand_geometry.py.

Run:  python gui.py

Layout:
  left   - enroll, enrolled people, threshold, check, evaluate
  middle - hand image + result
  right  - system performance: FAR, FRR, EER, accuracy, confusion matrix, FAR/FRR graph
"""

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk

import hand_geometry as hg

FILE_TYPES = [("Images", "*.jpg *.jpeg *.png *.bmp")]
GREEN, RED, BLUE, GRAY = "#188038", "#d93025", "#1a73e8", "#5f6368"
MONO = ("Consolas", 9)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hand Geometry Recognition")
        self.resizable(False, False)

        self.db = hg.load_templates()
        self.photo = None          # keep a reference so the image isn't garbage-collected
        self.evaluation = None     # cached evaluation (features computed once)
        self.current_view = None   # function(threshold) that redraws the middle panel
        self.threshold_var = tk.DoubleVar(value=hg.DEFAULT_THRESHOLD)

        left = ttk.Frame(self, padding=12)
        left.grid(row=0, column=0, sticky="ns")
        middle = ttk.Frame(self, padding=12)
        middle.grid(row=0, column=1, sticky="n")
        right = ttk.Frame(self, padding=12)
        right.grid(row=0, column=2, sticky="n")

        self.build_left(left)
        self.build_middle(middle)
        self.build_right(right)
        self.refresh_users()
        self.reset_performance("Run an evaluation to see FAR and FRR.")

    # ================================================================
    # Layout
    # ================================================================
    def build_left(self, parent):
        # 1. Enroll
        enroll = ttk.LabelFrame(parent, text="1. Enroll", padding=10)
        enroll.pack(fill="x")
        ttk.Label(enroll, text="Name:").pack(anchor="w")
        self.name_var = tk.StringVar()
        ttk.Entry(enroll, textvariable=self.name_var, width=30).pack(fill="x")
        ttk.Button(enroll, text="Select hand images (3 or more)...",
                   command=self.enroll_selected).pack(fill="x", pady=(6, 0))
        ttk.Button(enroll, text="Rebuild all from data/enroll folders",
                   command=self.rebuild_from_folders).pack(fill="x", pady=(4, 0))

        # Enrolled people
        users = ttk.LabelFrame(parent, text="Enrolled people", padding=10)
        users.pack(fill="x", pady=8)
        self.user_list = tk.Listbox(users, height=5)
        self.user_list.pack(fill="x")
        ttk.Button(users, text="Delete selected",
                   command=self.delete_user).pack(fill="x", pady=(6, 0))

        # Threshold
        thr = ttk.LabelFrame(parent, text="Threshold (lower = stricter)", padding=10)
        thr.pack(fill="x")
        self.slider = tk.Scale(thr, from_=0.0, to=10.0, resolution=0.01, orient="horizontal",
                               variable=self.threshold_var, showvalue=False, length=220,
                               command=lambda _v: self.on_threshold_change())
        self.slider.pack(fill="x")
        row = ttk.Frame(thr)
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text="Value:").pack(side="left")
        spin = ttk.Spinbox(row, from_=0.0, to=100.0, increment=0.05, width=8,
                           textvariable=self.threshold_var, command=self.on_threshold_change)
        spin.pack(side="left", padx=(4, 8))
        spin.bind("<Return>", lambda _e: self.on_threshold_change())
        spin.bind("<FocusOut>", lambda _e: self.on_threshold_change())
        ttk.Button(row, text="Default", width=8,
                   command=lambda: self.set_threshold(hg.DEFAULT_THRESHOLD)).pack(side="left")
        self.eer_button = ttk.Button(thr, text="Use EER threshold (FAR = FRR)",
                                     command=self.use_eer_threshold, state="disabled")
        self.eer_button.pack(fill="x", pady=(6, 0))

        # 2. Check
        check = ttk.LabelFrame(parent, text="2. Check hands", padding=10)
        check.pack(fill="x", pady=8)
        ttk.Button(check, text="Check one image...",
                   command=self.check_one).pack(fill="x")
        ttk.Button(check, text="Check all in data/inputs",
                   command=self.check_all).pack(fill="x", pady=(4, 0))

        # 3. Evaluate
        ev = ttk.LabelFrame(parent, text="3. Evaluate (FAR / FRR)", padding=10)
        ev.pack(fill="x")
        ttk.Button(ev, text="Evaluate labeled inputs",
                   command=self.run_evaluation).pack(fill="x")
        ttk.Button(ev, text="Save results to CSV",
                   command=self.save_csv).pack(fill="x", pady=(4, 0))

    def build_middle(self, parent):
        self.image_label = ttk.Label(parent, text="No image yet", anchor="center", width=42)
        self.image_label.pack()
        self.result_label = tk.Label(parent, text="", font=("Segoe UI", 15, "bold"))
        self.result_label.pack(pady=(8, 4))
        self.details = tk.Text(parent, width=48, height=15, font=MONO,
                               relief="flat", wrap="none", state="disabled")
        self.details.pack()

    def build_right(self, parent):
        perf = ttk.LabelFrame(parent, text="System performance", padding=10)
        perf.pack(fill="both")

        big = ttk.Frame(perf)
        big.pack(fill="x")
        self.far_label = tk.Label(big, font=("Segoe UI", 20, "bold"), width=9, fg=RED)
        self.far_label.pack(side="left", expand=True)
        self.frr_label = tk.Label(big, font=("Segoe UI", 20, "bold"), width=9, fg=BLUE)
        self.frr_label.pack(side="left", expand=True)

        self.metrics_label = tk.Label(perf, font=MONO, justify="left", anchor="w")
        self.metrics_label.pack(fill="x", pady=(6, 4))

        self.fig = Figure(figsize=(4.4, 2.9), dpi=100)
        self.ax = self.fig.add_subplot(1, 1, 1)
        self.canvas = FigureCanvasTkAgg(self.fig, master=perf)
        self.canvas.get_tk_widget().pack()
        self.threshold_line = None

    # ================================================================
    # Helpers
    # ================================================================
    def get_threshold(self):
        try:
            return round(float(self.threshold_var.get()), 4)
        except (tk.TclError, ValueError):
            return None

    def set_threshold(self, value):
        self.threshold_var.set(round(value, 3))
        self.on_threshold_change()

    def on_threshold_change(self):
        """Called whenever the slider or the box changes. Everything updates instantly."""
        t = self.get_threshold()
        if t is None:
            return
        if self.evaluation:
            self.update_performance(t)
        if self.current_view:
            self.current_view(t)

    def refresh_users(self):
        self.user_list.delete(0, tk.END)
        for name, samples in self.db.items():
            self.user_list.insert(tk.END, f"{name}  ({len(samples)} images)")

    def show_image(self, bgr):
        if bgr is None:
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb).resize((300, 300)))
        self.image_label.configure(image=self.photo, text="")

    def show_result(self, title, color, details):
        self.result_label.configure(text=title, fg=color)
        self.details.configure(state="normal")
        self.details.delete("1.0", tk.END)
        self.details.insert("1.0", details)
        self.details.configure(state="disabled")

    def busy(self, on):
        self.config(cursor="watch" if on else "")
        self.update()

    def need_templates(self):
        if not self.db:
            messagebox.showwarning("Nobody enrolled", "Enroll at least one person first.")
            return False
        return True

    def templates_changed(self):
        """Distances change when templates change, so old results are no longer valid."""
        hg.save_templates(self.db)
        self.refresh_users()
        self.evaluation = None
        self.current_view = None
        self.eer_button.configure(state="disabled")
        self.reset_performance("Templates changed - run the evaluation again.")

    def system_rates_line(self, t):
        if not self.evaluation:
            return "System FAR / FRR: run an evaluation first"
        m = hg.error_rates(self.evaluation["records"], t)
        return f"System at this threshold: FAR {m['far']:.1f}%  |  FRR {m['frr']:.1f}%"

    # ================================================================
    # Performance panel
    # ================================================================
    def reset_performance(self, message):
        self.far_label.configure(text="FAR\n--")
        self.frr_label.configure(text="FRR\n--")
        self.metrics_label.configure(text=message, fg=GRAY)
        self.ax.clear()
        self.ax.text(0.5, 0.5, "No evaluation yet", ha="center", va="center", color=GRAY)
        self.ax.set_axis_off()
        self.threshold_line = None
        self.canvas.draw()

    def draw_curve(self):
        ev, t = self.evaluation, self.get_threshold() or 0
        ts = [c["threshold"] for c in ev["curve"]]
        self.ax.clear()
        self.ax.set_axis_on()
        self.ax.plot(ts, [c["far"] for c in ev["curve"]], color=RED, label="FAR")
        self.ax.plot(ts, [c["frr"] for c in ev["curve"]], color=BLUE, label="FRR")
        self.ax.axvline(ev["eer"]["threshold"], color="orange", linestyle=":", label="EER")
        self.threshold_line = self.ax.axvline(t, color="black", linestyle="--", label="Threshold")
        self.ax.set_xlabel("Threshold", fontsize=8)
        self.ax.set_ylabel("Error rate (%)", fontsize=8)
        self.ax.set_title("FAR and FRR vs Threshold", fontsize=9)
        self.ax.tick_params(labelsize=7)
        self.ax.legend(fontsize=7)
        self.ax.grid(True, alpha=0.4)
        self.fig.tight_layout()
        self.canvas.draw()

    def update_performance(self, t):
        ev = self.evaluation
        m, eer = hg.error_rates(ev["records"], t), ev["eer"]
        self.far_label.configure(text=f"FAR\n{m['far']:.1f}%")
        self.frr_label.configure(text=f"FRR\n{m['frr']:.1f}%")
        lines = [
            f"Threshold: {t}",
            f"Accuracy {m['accuracy']:5.1f}%  Precision {m['precision']:5.1f}%",
            f"Recall   {m['recall']:5.1f}%",
            f"EER ~ {(eer['far'] + eer['frr']) / 2:.1f}% at threshold {eer['threshold']:.3f}",
            "",
            "Confusion matrix      Accepted  Rejected",
            f"  Registered ({m['n_genuine']:>3})   TP {m['tp']:>4}   FN {m['fn']:>4}",
            f"  Unknown    ({m['n_impostor']:>3})   FP {m['fp']:>4}   TN {m['tn']:>4}",
        ]
        if m["n_genuine"] == 0 or m["n_impostor"] == 0:
            lines.append("\n! Need BOTH genuine and unknown test images")
        self.metrics_label.configure(text="\n".join(lines), fg="black")
        if self.threshold_line is not None:
            self.threshold_line.set_xdata([t, t])
            self.canvas.draw_idle()

    # ================================================================
    # Enroll
    # ================================================================
    def enroll_selected(self):
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Missing name", "Type a name first.")
            return
        paths = filedialog.askopenfilenames(title=f"Images of {name}'s hand",
                                            initialdir=hg.ENROLL_DIR, filetypes=FILE_TYPES)
        if not paths:
            return

        self.busy(True)
        added, failed, outline = hg.enroll_images(self.db, name, paths)
        self.busy(False)
        if not added:
            messagebox.showerror("Enroll failed", "No hand detected in the selected images.")
            return

        self.templates_changed()
        self.show_image(outline)
        msg = f"Added {added} image(s). {name} now has {len(self.db[name])}."
        if failed:
            msg += "\nSkipped (no hand found):\n  " + "\n  ".join(failed)
        if len(self.db[name]) < 3:
            msg += "\nTip: 3+ images per person gives a better template."
        self.show_result(f"Enrolled: {name}", BLUE, msg)

    def rebuild_from_folders(self):
        if not messagebox.askyesno(
                "Rebuild templates",
                "This replaces ALL current templates with the images in\n"
                "data/enroll/<person name>/\n\nContinue?"):
            return
        self.busy(True)
        db, summary = hg.rebuild_from_enroll_folder()
        self.busy(False)
        if not db:
            messagebox.showwarning(
                "Nothing found",
                "No images found. Make one folder per person inside data/enroll,\n"
                "e.g. data/enroll/Ahmed/hand1.jpg")
            return

        self.db = db
        self.templates_changed()
        lines = [f"{name}: {added} image(s)" + (f", skipped {len(failed)}" if failed else "")
                 for name, (added, failed) in summary.items()]
        self.show_result(f"Enrolled {len(db)} people", BLUE, "\n".join(lines))

    def delete_user(self):
        sel = self.user_list.curselection()
        if not sel:
            return
        name = list(self.db.keys())[sel[0]]
        if messagebox.askyesno("Delete", f"Delete {name}?"):
            del self.db[name]
            self.templates_changed()

    # ================================================================
    # Check
    # ================================================================
    def check_one(self):
        if not self.need_templates():
            return
        path = filedialog.askopenfilename(title="Hand image to check",
                                          initialdir=hg.INPUT_DIR, filetypes=FILE_TYPES)
        if not path:
            return

        self.busy(True)
        try:
            vec, outline = hg.process_image(path)
            best, dist, distances = hg.match(vec, self.db)
        except Exception as e:
            self.busy(False)
            messagebox.showerror("Error", str(e))
            return
        self.busy(False)
        self.show_image(outline)

        def view(t):
            lines = [f"Image: {os.path.basename(path)}",
                     f"Nearest: {best}   distance = {dist:.3f}",
                     f"Threshold: {t}",
                     self.system_rates_line(t),
                     "", "Distance to each person:"]
            lines += [f"  {n:<20} {d:7.3f}" for n, d in sorted(distances.items(), key=lambda x: x[1])]
            if dist <= t:
                self.show_result(f"ACCEPTED: {best}", GREEN, "\n".join(lines))
            else:
                self.show_result("UNKNOWN: Access denied", RED, "\n".join(lines))

        self.current_view = view
        view(self.get_threshold() or hg.DEFAULT_THRESHOLD)

    def check_all(self):
        if not self.need_templates():
            return
        paths = [p for p, _ in hg.collect_input_images()]
        if not paths:
            messagebox.showwarning("No inputs", f"Put images to check in:\n{hg.INPUT_DIR}")
            return

        self.busy(True)
        rows, last = [], None
        for p in paths:
            name = os.path.relpath(p, hg.INPUT_DIR)[-24:]
            try:
                vec, last = hg.process_image(p)
                best, dist, _ = hg.match(vec, self.db)
                rows.append((name, best, dist))
            except Exception:
                rows.append((name, None, None))
        self.busy(False)
        self.show_image(last)

        def view(t):
            lines = [f"{'Image':<24} {'Dist':>7}  Result", "-" * 46]
            accepted = 0
            for name, best, dist in rows:
                if dist is None:
                    lines.append(f"{name:<24} {'----':>7}  no hand found")
                elif dist <= t:
                    accepted += 1
                    lines.append(f"{name:<24} {dist:7.3f}  ACCEPTED {best}")
                else:
                    lines.append(f"{name:<24} {dist:7.3f}  UNKNOWN")
            lines += ["", self.system_rates_line(t)]
            self.show_result(f"{accepted}/{len(rows)} accepted  (threshold {t})", BLUE, "\n".join(lines))

        self.current_view = view
        view(self.get_threshold() or hg.DEFAULT_THRESHOLD)

    # ================================================================
    # Evaluate
    # ================================================================
    def run_evaluation(self):
        if not self.need_templates():
            return
        self.busy(True)
        try:
            ev = hg.evaluate(self.db)
        except Exception as e:
            self.busy(False)
            messagebox.showerror("Evaluation", str(e))
            return
        self.busy(False)

        self.evaluation = ev
        self.eer_button.configure(state="normal")
        max_d = max(r["distance"] for r in ev["records"])
        self.slider.configure(to=max(10.0, round(max_d * 1.1 + 0.5)))
        self.draw_curve()

        def view(t):
            lines = [f"{'Image':<22} {'Actual':<9} {'Nearest':<9} {'Dist':>6} Res", "-" * 54]
            for r in ev["records"]:
                lines.append(f"{r['image'][-22:]:<22} {r['actual'][:9]:<9} {r['predicted'][:9]:<9} "
                             f"{r['distance']:6.2f} {hg.classify(r, t)}")
            if ev["skipped"]:
                lines += ["", "Skipped (no hand found): " + ", ".join(ev["skipped"])]
            lines += ["", "TP = genuine accepted as the right person",
                      "FN = genuine rejected or matched to wrong person",
                      "FP = unknown accepted   TN = unknown rejected"]
            m = hg.error_rates(ev["records"], t)
            self.show_result(f"FAR {m['far']:.1f}%   |   FRR {m['frr']:.1f}%", BLUE, "\n".join(lines))

        self.current_view = view
        self.on_threshold_change()

    def use_eer_threshold(self):
        if self.evaluation:
            self.set_threshold(self.evaluation["eer"]["threshold"])

    def save_csv(self):
        if not self.evaluation:
            messagebox.showwarning("Save", "Run an evaluation first.")
            return
        t = self.get_threshold()
        path = hg.save_evaluation_csv(self.evaluation, t)
        messagebox.showinfo("Saved", f"Results at threshold {t} saved to:\n{path}")


if __name__ == "__main__":
    App().mainloop()
