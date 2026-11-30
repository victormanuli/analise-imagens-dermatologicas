#!/bin/bash
#SBATCH --job-name=ham_extrair
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=logs/extrair_%j.out
set -euo pipefail
cd ~/dermatologia
Z=data/raw/zip_aline/trabalho_aline.zip
T=$(mktemp -d -p data/raw)
unzip -q -o $Z HAM10000_images_part_1.zip HAM10000_images_part_2.zip -d $T
# confere com o MD5 publicado no Harvard Dataverse
echo "4639bfa73ab251610530a97c898e6e46  $T/HAM10000_images_part_1.zip" | md5sum -c -
echo "da43d6cc50f6613013be07e8986b384b  $T/HAM10000_images_part_2.zip" | md5sum -c -
sha256sum $T/HAM10000_images_part_*.zip
mkdir -p data/raw/images
unzip -q -o $T/HAM10000_images_part_1.zip -d data/raw/images
unzip -q -o $T/HAM10000_images_part_2.zip -d data/raw/images
rm -rf $T
find data/raw/images -type f | wc -l
chmod -R a-w data/raw/images
