import csv

OUR_GENOMES = "Our_Genomes.csv"
VGP_MASTER  = "VGP_master_list.csv"
NOT_FOUND   = "not_in_master_list.csv"
FOUND       = "found_in_master_list.csv"

# --- Load our species list ---
our_species = []
with open(OUR_GENOMES, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        name = row["Species"].strip().replace("_", " ")
        our_species.append(name)

# --- Load VGP master list ---
# The file has 3 header rows: row 1 is blank, row 2 is the real header,
# row 3 is a sub-header continuation. Data starts at row 4.
vgp_records = {}  # scientific name (lowercase) -> list of (original name, assembly date)
with open(VGP_MASTER, newline="", encoding="utf-8-sig") as f:
    reader = csv.reader(f)
    rows = list(reader)

# Row index 1 (0-based) is the real header row
# Normalize non-breaking spaces in header cells before indexing
header = [h.replace("\xa0", " ") for h in rows[1]]
sci_col  = header.index("scientific name")
date_col = header.index("assembly date,")

for row in rows[3:]:  # data starts at index 3
    if len(row) <= max(sci_col, date_col):
        continue
    sci_name = row[sci_col].strip()
    asm_date = row[date_col].strip()
    if not sci_name:
        continue
    key = sci_name.lower()
    if key not in vgp_records:
        vgp_records[key] = []
    vgp_records[key].append({"scientific_name": sci_name, "assembly_date": asm_date})

# --- Match ---
not_found = []
found     = []

for name in our_species:
    key = name.lower()
    if key in vgp_records:
        for record in vgp_records[key]:
            found.append({
                "our_species": name,
                "scientific_name": record["scientific_name"],
                "assembly_date":   record["assembly_date"],
            })
    else:
        not_found.append({"species": name})

# --- Write outputs ---
with open(NOT_FOUND, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["species"])
    writer.writeheader()
    writer.writerows(not_found)

with open(FOUND, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["our_species", "scientific_name", "assembly_date"])
    writer.writeheader()
    writer.writerows(found)

print(f"Total species in our list : {len(our_species)}")
print(f"  Found in VGP master     : {len(set(r['our_species'] for r in found))}")
print(f"  Not found               : {len(not_found)}")
print(f"  Found rows (incl. dups) : {len(found)}")
print(f"\nOutputs written to '{NOT_FOUND}' and '{FOUND}'")
