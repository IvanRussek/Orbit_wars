# %%
import re
import matplotlib.pyplot as plt


# %%
text = """#TeamMembersScoreAgentsLast
1Isaiah @ Tufa Labs
1737.2
2
1d
2Jake Will
1675.8
2
4d
3Boey
1577.6
2
5h
4Hober Malloc
1558.7
2
4h
5flg
1551.7
2
15h
6Felix M Neumann
1523.5
2
2d
7M & J & M.ver2
1505.3
2
5h
8moriiiiiiiiim
1503.2
2
17h
9Audun Ljone Henriksen
1502.4
2
4d
10Xiangyu Liu
1500.9
2
2h
11Vadasz & Ascalon
1495.4
2
16h
12dragon warrior
1486.6
2
4h
13jonathan breitgand
1471.1
2
10h
14One Man Wrecking Machine
1458.8
2
3h
15linrock
1449.6
2
1h
16Yuki Okumura
1442.9
2
8h
17213tubo
1440.9
2
1d
18skalermo
1436.2
2
2d
19Orbit Goblins
1432.8
2
11h
20Azat Akhtyamov
1432.0
2
3h
21Controlvector
1430.9
2
12d
22CurveCowboy
1430.8
2
1d
23bowwowforeach
1430.4
2
11h
24Slawek Biel
1418.1
2
1d
25Luca
1416.7
2
18h
26LuckyXC&me
1411.3
2
5h
27TonyK
1400.7
2
4d
28Abhyuday
1398.9
2
7h
29typeIIIfairy
1396.2
2
3h
30Artem
1395.8
2
8h
31Gregor Lied
1395.1
2
10h
32Nebraskinator
1394.3
2
13h
33Piotr Gabrys
1392.5
2
2h
34Scool
1391.0
2
2d
35vkhydras
1389.8
2
11h
36ma name
1388.4
2
10h
37Ebi
1378.5
2
4h
38Sheeesh---
1378.1
2
1d
39Guanshuo Xu
1371.5
2
6h
40Luke Li
1368.6
2
13h
41draven
1364.2
2
5d
42CPMP
1363.2
2
18h
43saharan
1362.9
2
24d
44Tim Krige
1359.8
2
12h
453Comets
1357.0
2
21d
46Harm Buisman
1355.1
2
3h
47XtraLearning
1353.0
2
6h
48cununn
1349.7
2
9h
49Mooegi
1347.4
2
3d
"""

reg = r"\d{4}\.\d"

f = re.findall(reg, text)
nums = [float(x) for x in f]

plt.plot(nums)
plt.show()
# %%
