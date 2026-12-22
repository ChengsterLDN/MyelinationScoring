"""LIF EXTRACTION

Unpacks Leica .lif files into PNG images, one per slice and channel. Asks which
channel is nuclei, mbp or pillar the first time it meets each channel setup.

Saves in the current folder:
  <file>_extracted_pngs/<series>/<channel>/<series>_c<n>_<colour>_z<n>_t<n>.png
"""

import sys
import os
import glob
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk, ImageOps
from readlif.reader import LifFile
import numpy as np
from matplotlib import pyplot
import matplotlib.colors as mcolors
import re

# What a channel can be ("skip" = do not extract)
CHANNEL_ROLES = ["nuclei", "mbp", "pillar", "skip"]


class LIFProcessor:
    """Unpacks LIF files and keeps track of the channel choices."""

    def __init__(self):
        """Set the suggested channel order and the image colours."""
        # Suggested answer for the dialog; the user always confirms it
        self.default_channel_guess = {0: "nuclei", 1: "mbp", 2: "pillar"}
        self.yellow_cmap = mcolors.LinearSegmentedColormap.from_list('yellow_cmap', ['black', 'yellow'])
        self.cyan_cmap = mcolors.LinearSegmentedColormap.from_list('cyan_cmap', ['black', 'cyan'])
        # Choices already made, so each channel setup is only asked about once
        self.confirmed_mappings = {}
        self._tk_root = None  # hidden window that the dialogs need

    def clean_filename(self, filename):
        """Replace characters that are not allowed in filenames."""
        filename = filename.strip()
        filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
        filename = re.sub(r'\s+', ' ', filename)
        return filename

    # CHOOSING THE CHANNELS

    def _collect_xml_image_elements(self, tree, return_list=None):
        """List the image entries in the file's metadata.
        The order must match readlif, so entry i describes image i."""
        if return_list is None:
            return_list = []

        children = tree.findall("./Children/Element")
        if len(children) < 1:
            children = tree.findall("./Element")

        for item in children:
            has_sub_children = len(item.findall("./Children/Element/Data")) > 0
            is_image = len(item.findall("./Data/Image")) > 0

            if is_image:
                return_list.append(item)
            if has_sub_children:
                self._collect_xml_image_elements(item, return_list)

        return return_list

    def get_channel_hints(self, lif_file, img_index):
        """Read the colour and dye name of each channel from the metadata.
        These are only hints, because labs use the colours differently."""
        try:
            xml_elements = self._collect_xml_image_elements(lif_file.xml_root)
            item = xml_elements[img_index]
            channel_descs = item.findall(
                "./Data/Image/ImageDescription/Channels/ChannelDescription"
            )
            hints = []
            for c in channel_descs:
                lut = c.attrib.get("LUTName", "")
                quantity = c.attrib.get("NameOfMeasuredQuantity", "")
                hint = " / ".join(x for x in [lut, quantity] if x) or "unknown"
                hints.append(hint)
            return hints
        except Exception as e:
            print(f"  Could not read channel metadata hints: {e}")
            return []

    def _make_preview_thumbnail(self, lif_image, channel, size=110):
        """Make a small preview of one channel from the middle slice."""
        try:
            z_mid = (lif_image.dims.z if hasattr(lif_image.dims, 'z') else 1) // 2
            pil_frame = lif_image.get_frame(t=0, z=z_mid, c=channel)
            frame = pil_frame.convert("L")
            frame = ImageOps.autocontrast(frame)
            frame.thumbnail((size, size))
            return frame
        except Exception as e:
            print(f"  Could not build preview for channel {channel}: {e}")
            return Image.new("L", (size, size), color=40)

    def _get_root(self):
        """Create the hidden main window that the dialogs need."""
        if self._tk_root is None:
            self._tk_root = tk.Tk()
            self._tk_root.withdraw()
        return self._tk_root

    def confirm_channel_mapping(self, series_name, n_channels, hints, lif_image):
        """Show a preview of each channel and ask the user what it is.
        Returns the choice for each channel."""
        root = self._get_root()
        dialog = tk.Toplevel(root)
        dialog.title(f"Confirm channel assignment - {series_name}")
        dialog.grab_set()

        tk.Label(
            dialog,
            text=(f"Series: {series_name}\n"
                  "Check each channel's preview/metadata hint and assign its identity.\n"
                  "This mapping will be reused for other series with the same channel setup."),
            justify="left"
        ).grid(row=0, column=0, columnspan=n_channels, padx=10, pady=(10, 5), sticky="w")

        result = {}
        photo_refs = []  # keep references alive, tkinter needs this
        role_vars = []

        for c in range(n_channels):
            col_frame = tk.Frame(dialog, bd=1, relief="groove", padx=6, pady=6)
            col_frame.grid(row=1, column=c, padx=6, pady=6)

            thumb = self._make_preview_thumbnail(lif_image, c)
            photo = ImageTk.PhotoImage(thumb)
            photo_refs.append(photo)
            tk.Label(col_frame, image=photo).pack()

            hint_text = hints[c] if c < len(hints) else "unknown"
            tk.Label(col_frame, text=f"Channel {c}\nLUT/dye hint: {hint_text}",
                     justify="center").pack(pady=(4, 4))

            guess = self.default_channel_guess.get(c, "skip")
            if guess not in CHANNEL_ROLES:
                guess = "skip"
            var = tk.StringVar(value=guess)
            role_vars.append(var)
            ttk.OptionMenu(col_frame, var, guess, *CHANNEL_ROLES).pack()

        def on_confirm():
            """Store the choices and close the window."""
            for c, var in enumerate(role_vars):
                result[c] = var.get()
            dialog.destroy()

        tk.Button(dialog, text="Confirm mapping", command=on_confirm).grid(
            row=2, column=0, columnspan=n_channels, pady=10
        )

        dialog.protocol("WM_DELETE_WINDOW", on_confirm)
        root.wait_window(dialog)
        return result

    def resolve_channel_mapping(self, lif_file, img_index, series_name, lif_image):
        """Return what each channel is, asking only once for each channel setup."""
        n_channels = lif_image.channels
        hints = self.get_channel_hints(lif_file, img_index)
        # Fill in any missing hints
        hints = (hints + ["unknown"] * n_channels)[:n_channels]
        signature = tuple(hints)

        if signature not in self.confirmed_mappings:
            print(f"  New channel setup detected {signature} - asking for confirmation")
            mapping = self.confirm_channel_mapping(series_name, n_channels, hints, lif_image)
            self.confirmed_mappings[signature] = mapping
        else:
            mapping = self.confirmed_mappings[signature]

        return mapping

    def browse_lif_file(self):
        """Ask the user to choose one or more LIF files."""
        root = tk.Tk()
        root.withdraw()  # Hide the main window

        file_paths = filedialog.askopenfilenames(
            title="Select LIF file(s)",
            filetypes=[("LIF files", "*.lif"), ("All files", "*.*")]
        )

        root.destroy()
        return file_paths

    def process_lif_file(self, lif_file_path):
        """Unpack one LIF file. Returns True if it worked."""
        try:
            print(f"Processing {os.path.basename(lif_file_path)}")
            lif_file = LifFile(lif_file_path)

            base_name = os.path.splitext(os.path.basename(lif_file_path))[0]
            base_name = self.clean_filename(base_name)
            output_dir = f'./{base_name}_extracted_pngs'
            os.makedirs(output_dir, exist_ok=True)

            all_images = list(lif_file.get_iter_image())
            print(f"Found {len(all_images)} images in LIF file")

            for img_index, lif_image in enumerate(all_images):
                series_name = self.clean_filename(lif_image.name)
                print(f"Processing image {img_index + 1}/{len(all_images)}: {series_name}")
                dims = lif_image.dims
                print(f"  Dimensions: {dims}")
                print(f"  Channels: {lif_image.channels}")

                # Create series folder first, then channel subfolders within it
                series_dir = os.path.join(output_dir, series_name)
                os.makedirs(series_dir, exist_ok=True)

                # Ask what each channel is
                channel_role = self.resolve_channel_mapping(lif_file, img_index, series_name, lif_image)
                print(f"  Confirmed channel mapping: {channel_role}")

                # Create channel subfolders only for roles actually in use
                for channel, role in channel_role.items():
                    if role == "skip":
                        continue
                    channel_dir = os.path.join(output_dir, series_name, role)
                    os.makedirs(channel_dir, exist_ok=True)

                for channel, role in channel_role.items():
                    if role == "skip":
                        print(f"  Channel {channel} skipped by user")
                        continue
                    if channel >= lif_image.channels:
                        print(f"  Channel {channel} not available (only {lif_image.channels} channels)")
                        continue

                    # The mbp channel leaves out its first and last slice
                    if role == "mbp":
                        z_total = dims.z if hasattr(dims, 'z') else 1
                        z_used = z_total - 2 if z_total > 2 else z_total
                        print(f"  Processing channel {channel} (mbp) - using {z_used} of {z_total} z-slices")
                        z_start = 1  # Skip first slice (index 0)
                        z_end = (dims.z if hasattr(dims, 'z') else 1) - 1  # Skip last slice
                        z_range = range(z_start, z_end) if z_end > z_start else range(0, 1)
                    else:
                        # For other roles, use all z-slices
                        z_range = range(dims.z if hasattr(dims, 'z') else 1)

                    for z in z_range:
                        for t in range(dims.t if hasattr(dims, 't') else 1):
                            try:
                                pil_image = lif_image.get_frame(t=t, z=z, c=channel)
                                np_image = np.array(pil_image)

                                if np_image.max() > np_image.min():
                                    normalized_image = (np_image - np_image.min()) / (np_image.max() - np_image.min())
                                else:
                                    normalized_image = np_image

                                # Yellow for pillars, cyan for the rest
                                if role == "pillar":
                                    colored_image = self.yellow_cmap(normalized_image)
                                    channel_name = "yellow"
                                else:  # nuclei / mbp
                                    colored_image = self.cyan_cmap(normalized_image)
                                    channel_name = "cyan"

                                rgb_image = (colored_image[:, :, :3] * 255).astype(np.uint8)
                                img = Image.fromarray(rgb_image, 'RGB')

                                channel_dir = os.path.join(output_dir, series_name, role)
                                filename = f'{series_name}_c{channel}_{channel_name}_z{z}_t{t}.png'
                                filename = self.clean_filename(filename)
                                filepath = os.path.join(channel_dir, filename)

                                img.save(filepath, format='PNG')
                                print(f"    Saved: {os.path.join(role, series_name, filename)}")

                            except Exception as e:
                                print(f"    Error processing frame: {e}")

            print(f"Finished processing {os.path.basename(lif_file_path)}")
            return True

        except Exception as e:
            print(f"Error processing {lif_file_path}: {e}")
            return False

    def main(self):
        """Choose the files, then unpack each one."""
        print("LIF to PNG Extractor")
        print("=" * 50)

        lif_files = self.browse_lif_file()

        if not lif_files:
            print("No files selected!")
            input("Press Enter to exit...")
            return

        print(f"Selected {len(lif_files)} LIF file(s):")
        for lif_file in lif_files:
            print(f"  - {os.path.basename(lif_file)}")

        print("\nStarting processing...")
        for lif_file in lif_files:
            if lif_file.lower().endswith('.lif'):
                self.process_lif_file(lif_file)
            else:
                print(f"Skipping non-LIF file: {os.path.basename(lif_file)}")

        print("\nProcessing complete!")
        if self._tk_root is not None:
            self._tk_root.destroy()
        input("Press Enter to exit...")


if __name__ == "__main__":
    processor = LIFProcessor()
    processor.main()
