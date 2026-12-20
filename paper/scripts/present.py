"""Last typesetting pass. Attribute the proposed router without changing numeric cells."""
from pathlib import Path
import re
root=Path(__file__).resolve().parent
if root.name=='scripts':root=root.parent
for p in (root/'tables').glob('*.tex'):
    s=p.read_text()
    out=re.sub(r'(?m)(^|& )RFR(?= &)',r'\1RFR (ours)',s)
    if out!=s:p.write_text(out)
