#!/bin/bash

source ~/.venv/temp/bin/activate
export_dir="$DATA/CyberOgre/data/unsorted/raw/SignalExport"
sigexport --source ~/snap/signal-desktop/current/.config/Signal --chats "Rote Oger" "$export_dir" #--no-attachments --no-stickers
rm -rf "$export_dir/exported_stickers" "$export_dir/RoteOger/media"
