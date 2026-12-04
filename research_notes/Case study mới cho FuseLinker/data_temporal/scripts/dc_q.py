import sys, pg8000.native as pg
c = pg.Connection(user="drugman", password="dosage", host="unmtid-dbs.net", port=5433, database="drugcentral", timeout=60)
for q in sys.argv[1:]:
    print("##", q)
    r = c.run(q)
    for row in r[:200]: print(row)
    print("rows:", len(r))
