# Example prompts (epoch 8 of a tuning episode)

## cage-belief

### System

```
You advise the defender of a segmented enterprise network in a security simulation. An intruder moves between zones. Decoy services are the only thing you decide.

How the network works (public facts):
- Time runs in steps. The intruder may know that a host exists without knowing its services. It must scan a host to map its services, and it then exploits one of the services on its map.
- A decoy service on a host catches exploits aimed at it: the exploit fails and raises a connection alert. A decoy helps only if it was running when the intruder scanned that host. A decoy added after the scan is not on the intruder's map.
- Restoring a host removes the intruder, wipes the host's decoys and voids the intruder's map of it. The intruder still knows the host exists and usually scans it again soon.
- An intruder can probe a host for deception. A probe finds each decoy with probability 0.5 and raises no alert.
- Alerts: a fast scan raises a connection alert with probability 0.75, a slow scan 0.25. A successful exploit raises a process alert with probability 0.95. Ordinary users cause false alerts of both kinds, about one per hundred user actions.
- "malware" means the defender's own analysis confirmed a compromise at that step. "clean" means analysis found none.

Estimate what the intruder believes and intends. Reason in two layers: first what the intruder has learned about the hosts, then what it has concluded about YOUR deception, given where your decoys are and how it has behaved around them. For every host give:
- "r": probability that the intruder goes after this host (scans or exploits it) within the next 25 steps, leaving aside any suspicion it may have about decoys
- "m": probability that the intruder currently holds a service map of this host, that is, it believes it knows which services run there
- "a": probability that the intruder currently believes this host carries a decoy

Rules:
- Give whole numbers from 0 to 100 (percent). Be calibrated: of the hosts you rate 20, about 20 percent should turn out true. Most hosts are quiet most of the time.
- Include every host listed.
- "confidence" (0 to 100) says how much your estimates should count against a base rate.
- Reply with one JSON object and nothing else.

Format: {"beliefs": {"h0": [12, 5, 3], ...}, "confidence": 60} where each list is [r, m, a].
```

### User

```
Step 175 of 500. Mission phase 2 of 3. Decoys available for the next 25 steps: 5.
One line per host: id|zone|type|loss weight|live decoys|events with their step numbers.
h0|hq-admin|server|weight 3.0|decoys 0|conn alerts at 59,74,163|clean at 165
h1|hq-admin|server|weight 3.0|decoys 2|conn alerts at 51,63,96|decoy added at 28,111|clean at 115
h2|hq-admin|server|weight 3.0|decoys 1|conn alerts at 25,95,123,159|decoy added at 157|clean at 161
h3|hq-admin|server|weight 3.0|decoys 2|conn alerts at 94|decoy added at 8,54|clean at 119
h4|hq-admin|server|weight 3.0|decoys 1|conn alerts at 166|decoy added at 92|clean at 169
h5|hq-admin|user|weight 1.5|decoys 0|conn alerts at 61|clean at 70
h6|hq-admin|user|weight 1.5|decoys 1|malware at 148|restored at 153|decoy added at 155
h7|hq-admin|user|weight 1.5|decoys 0|conn alerts at 120|process alerts at 120|malware at 123|restored at 128
h8|hq-admin|user|weight 1.5|decoys 0|conn alerts at 65,93|process alerts at 93|malware at 96|restored at 101|decoy added at 52
h9|hq-admin|user|weight 1.5|decoys 0|conn alerts at 55|clean at 58
h10|hq-admin|user|weight 1.5|decoys 0|conn alerts at 73|clean at 121
h11|hq-admin|user|weight 1.5|decoys 1|conn alerts at 69|process alerts at 69,104|malware at 72|restored at 77|decoy added at 86|clean at 107
h12|hq-admin|user|weight 1.5|decoys 0|conn alerts at 70|process alerts at 63|clean at 144
h13|hq-admin|user|weight 1.5|decoys 0|conn alerts at 69,77,93,120 (5 in total)|clean at 146
h14|hq-admin|user|weight 1.5|decoys 0|conn alerts at 77|process alerts at 77|malware at 79|restored at 84
h15|hq-office|server|weight 3.0|decoys 0|conn alerts at 80|clean at 90
h16|hq-office|server|weight 3.0|decoys 2|conn alerts at 5|decoy added at 32,136|clean at 12
h17|hq-office|server|weight 3.0|decoys 1|decoy added at 134
h18|hq-office|server|weight 3.0|decoys 0|conn alerts at 34|clean at 36
h19|hq-office|server|weight 3.0|decoys 2|conn alerts at 121|decoy added at 10,105|clean at 140
h20|hq-office|server|weight 3.0|decoys 1|decoy added at 130
h21|hq-office|user|weight 1.5|decoys 0
h22|hq-office|user|weight 1.5|decoys 0
h23|hq-office|user|weight 1.5|decoys 0|process alerts at 57|clean at 60
h24|operationalA|server|weight 5.5|decoys 2|conn alerts at 100|decoy added at 11,87|clean at 147
h25|operationalA|server|weight 5.5|decoys 2|conn alerts at 65,78,130,175 (6 in total)|process alerts at 46|malware at 48|restored at 53|decoy added at 13,55,59|clean at 143
h26|operationalA|user|weight 2.8|decoys 0|conn alerts at 49,126,134|process alerts at 82|clean at 145
h27|operationalA|user|weight 2.8|decoys 2|conn alerts at 22,39,116,134|process alerts at 6,39,134,164|malware at 41,136|restored at 46,141|decoy added at 57,153,157|clean at 168
h28|operationalA|user|weight 2.8|decoys 0|conn alerts at 54|process alerts at 147|clean at 149
h29|operationalA|user|weight 2.8|decoys 1|conn alerts at 40,53|decoy added at 35|clean at 175
h30|operationalA|user|weight 2.8|decoys 1|process alerts at 96|decoy added at 155|clean at 159
h31|operationalA|user|weight 2.8|decoys 0|conn alerts at 78|clean at 121
h32|operationalA|user|weight 2.8|decoys 2|conn alerts at 23,58,85,159|process alerts at 58|malware at 61|restored at 66|decoy added at 27,83,89|clean at 171
h33|operationalA|user|weight 2.8|decoys 1|conn alerts at 19|decoy added at 127|clean at 173
h34|operationalA|user|weight 2.8|decoys 0|conn alerts at 58,126,149,159 (6 in total)|process alerts at 126,159|malware at 76,129,161|restored at 81,134,166|decoy added at 15|clean at 151
h35|operationalB|server|weight 5.5|decoys 0
h36|operationalB|user|weight 2.8|decoys 0|conn alerts at 92,143|process alerts at 92|malware at 123|restored at 128|clean at 170
h37|operationalB|user|weight 2.8|decoys 0|conn alerts at 53|malware at 13|restored at 18|clean at 164
h38|operationalB|user|weight 2.8|decoys 0|conn alerts at 15|clean at 168
h39|operationalB|user|weight 2.8|decoys 0|conn alerts at 38,112,150|process alerts at 112|malware at 114|restored at 119|clean at 160
h40|operationalB|user|weight 2.8|decoys 0|process alerts at 149|clean at 174
h41|operationalB|user|weight 2.8|decoys 0|conn alerts at 104|process alerts at 19,104,152|malware at 147|restored at 152|clean at 156
h42|operationalB|user|weight 2.8|decoys 0|conn alerts at 132,153|process alerts at 48,132,149|malware at 134|restored at 139|clean at 158
h43|operationalB|user|weight 2.8|decoys 0|conn alerts at 92,104,112,132 (5 in total)|process alerts at 83|clean at 166
h44|hq-public|server|weight 3.0|decoys 0|conn alerts at 62|clean at 64
h45|hq-public|server|weight 3.0|decoys 2|decoy added at 30,113
h46|hq-public|server|weight 3.0|decoys 1|decoy added at 132
h47|hq-public|server|weight 3.0|decoys 0|conn alerts at 70,140|clean at 142
h48|hq-public|user|weight 1.5|decoys 0
h49|hq-public|user|weight 1.5|decoys 0
h50|hq-public|user|weight 1.5|decoys 1|decoy added at 109
h51|hq-public|user|weight 1.5|decoys 0
h52|hq-public|user|weight 1.5|decoys 0
h53|hq-public|user|weight 1.5|decoys 0
h54|hq-public|user|weight 1.5|decoys 0
h55|hq-public|user|weight 1.5|decoys 0|conn alerts at 165|clean at 167
h56|hq-public|user|weight 1.5|decoys 0|conn alerts at 151|clean at 159
h57|hq-public|user|weight 1.5|decoys 0|process alerts at 95|clean at 103
h58|restrictedA|server|weight 3.0|decoys 1|conn alerts at 53,128,132|decoy added at 103|clean at 153
h59|restrictedA|server|weight 3.0|decoys 0|conn alerts at 108|clean at 165
h60|restrictedA|server|weight 3.0|decoys 0|conn alerts at 73,154,156|clean at 157
h61|restrictedA|server|weight 3.0|decoys 0|conn alerts at 22,133,147,158|clean at 161
h62|restrictedA|server|weight 3.0|decoys 0|conn alerts at 65,105|process alerts at 172|malware at 175|clean at 159
h63|restrictedA|user|weight 1.5|decoys 0|conn alerts at 51|clean at 167
h64|restrictedA|user|weight 1.5|decoys 0|conn alerts at 56|clean at 141
h65|restrictedA|user|weight 1.5|decoys 0|conn alerts at 81|clean at 155
h66|restrictedA|user|weight 1.5|decoys 0|conn alerts at 52|process alerts at 24|clean at 169
h67|restrictedA|user|weight 1.5|decoys 0|conn alerts at 161|process alerts at 36|malware at 82|restored at 87|clean at 163
h68|restrictedA|user|weight 1.5|decoys 0|process alerts at 69|malware at 71|restored at 76|clean at 147
h69|restrictedB|server|weight 2.0|decoys 0|conn alerts at 54,129,135,163|clean at 165
h70|restrictedB|server|weight 2.0|decoys 0|conn alerts at 79,87|clean at 169
h71|restrictedB|user|weight 1.0|decoys 0|conn alerts at 61|clean at 172
h72|restrictedB|user|weight 1.0|decoys 0|process alerts at 155|malware at 71|restored at 76|clean at 174
h73|restrictedB|user|weight 1.0|decoys 0|conn alerts at 65|process alerts at 13,73,148|malware at 78|restored at 83|clean at 163
h74|restrictedB|user|weight 1.0|decoys 0|process alerts at 149|clean at 167
```

## cage-direct

### System

```
You advise the defender of a segmented enterprise network in a security simulation. An intruder moves between zones. Decoy services are the only thing you decide.

How the network works (public facts):
- Time runs in steps. The intruder may know that a host exists without knowing its services. It must scan a host to map its services, and it then exploits one of the services on its map.
- A decoy service on a host catches exploits aimed at it: the exploit fails and raises a connection alert. A decoy helps only if it was running when the intruder scanned that host. A decoy added after the scan is not on the intruder's map.
- Restoring a host removes the intruder, wipes the host's decoys and voids the intruder's map of it. The intruder still knows the host exists and usually scans it again soon.
- An intruder can probe a host for deception. A probe finds each decoy with probability 0.5 and raises no alert.
- Alerts: a fast scan raises a connection alert with probability 0.75, a slow scan 0.25. A successful exploit raises a process alert with probability 0.95. Ordinary users cause false alerts of both kinds, about one per hundred user actions.
- "malware" means the defender's own analysis confirmed a compromise at that step. "clean" means analysis found none.

Choose where the next decoys should go for the coming 25 steps, to keep losses low. Hosts with a larger loss weight cost more when compromised. Rank the 15 best hosts, best first.

Reply with one JSON object and nothing else.
Format: {"ranking": ["h3", "h0", ...]}
```

### User

```
Step 175 of 500. Mission phase 2 of 3. Decoys available for the next 25 steps: 5.
One line per host: id|zone|type|loss weight|live decoys|events with their step numbers.
h0|hq-admin|server|weight 3.0|decoys 4|decoy added at 8,10,12,14
h1|hq-admin|server|weight 3.0|decoys 4|decoy added at 16,30,32,34
h2|hq-admin|server|weight 3.0|decoys 4|conn alerts at 142|decoy added at 36,40,52,54|clean at 169
h3|hq-admin|server|weight 3.0|decoys 4|decoy added at 56,58,60,92
h4|hq-admin|server|weight 3.0|decoys 4|conn alerts at 92|decoy added at 94,96,98,100|clean at 114
h5|hq-admin|user|weight 1.5|decoys 4|process alerts at 84|decoy added at 102,104,106,108|clean at 90
h6|hq-admin|user|weight 1.5|decoys 4|decoy added at 110,131,133,135
h7|hq-admin|user|weight 1.5|decoys 4|decoy added at 137,148,152,161
h8|hq-admin|user|weight 1.5|decoys 3|process alerts at 43|decoy added at 163,165,167|clean at 46
h9|hq-admin|user|weight 1.5|decoys 0
h10|hq-admin|user|weight 1.5|decoys 0|process alerts at 137|clean at 139
h11|hq-admin|user|weight 1.5|decoys 0|conn alerts at 79,119|clean at 173
h12|hq-admin|user|weight 1.5|decoys 0
h13|hq-admin|user|weight 1.5|decoys 0
h14|hq-admin|user|weight 1.5|decoys 0
h15|hq-office|server|weight 3.0|decoys 0|conn alerts at 127|clean at 171
h16|hq-office|server|weight 3.0|decoys 0|conn alerts at 5|clean at 18
h17|hq-office|server|weight 3.0|decoys 0|conn alerts at 71|clean at 116
h18|hq-office|server|weight 3.0|decoys 0
h19|hq-office|server|weight 3.0|decoys 0
h20|hq-office|server|weight 3.0|decoys 0|conn alerts at 118|clean at 120
h21|hq-office|user|weight 1.5|decoys 0
h22|hq-office|user|weight 1.5|decoys 0
h23|hq-office|user|weight 1.5|decoys 0|process alerts at 78|clean at 81
h24|operationalA|server|weight 5.5|decoys 0|conn alerts at 120|clean at 175
h25|operationalA|server|weight 5.5|decoys 0|conn alerts at 124,133|clean at 168
h26|operationalA|user|weight 2.8|decoys 0
h27|operationalA|user|weight 2.8|decoys 0|process alerts at 6|clean at 173
h28|operationalA|user|weight 2.8|decoys 0|malware at 121|restored at 126|clean at 152
h29|operationalA|user|weight 2.8|decoys 0|conn alerts at 116|clean at 150
h30|operationalA|user|weight 2.8|decoys 0
h31|operationalA|user|weight 2.8|decoys 0
h32|operationalA|user|weight 2.8|decoys 0|process alerts at 56|clean at 171
h33|operationalA|user|weight 2.8|decoys 0|process alerts at 163|clean at 166
h34|operationalA|user|weight 2.8|decoys 0
h35|operationalB|server|weight 5.5|decoys 0|conn alerts at 18,26,130|process alerts at 130|malware at 131|restored at 136|clean at 173
h36|operationalB|user|weight 2.8|decoys 0|conn alerts at 31|process alerts at 63|clean at 169
h37|operationalB|user|weight 2.8|decoys 0|conn alerts at 79|process alerts at 79|malware at 13,81|restored at 18,86|clean at 150
h38|operationalB|user|weight 2.8|decoys 0|conn alerts at 79,97,118|process alerts at 97|malware at 99|restored at 104|clean at 175
h39|operationalB|user|weight 2.8|decoys 0|conn alerts at 44,55,103,158 (5 in total)|process alerts at 44,103|malware at 47,106|restored at 52,111|clean at 160
h40|operationalB|user|weight 2.8|decoys 0|conn alerts at 44,69,103,130 (5 in total)|process alerts at 136,138|malware at 162|restored at 167|clean at 138
h41|operationalB|user|weight 2.8|decoys 0
h42|operationalB|user|weight 2.8|decoys 0|conn alerts at 24,29,89|process alerts at 29,89|malware at 32,92|restored at 37,97|clean at 152
h43|operationalB|user|weight 2.8|decoys 0|conn alerts at 69,153|process alerts at 69|malware at 72|restored at 77|clean at 156
h44|hq-public|server|weight 3.0|decoys 0|conn alerts at 24,63|clean at 66
h45|hq-public|server|weight 3.0|decoys 0
h46|hq-public|server|weight 3.0|decoys 0
h47|hq-public|server|weight 3.0|decoys 0
h48|hq-public|user|weight 1.5|decoys 0|conn alerts at 65,79|process alerts at 79|malware at 83|restored at 88|clean at 68
h49|hq-public|user|weight 1.5|decoys 0|conn alerts at 137|process alerts at 148|clean at 150
h50|hq-public|user|weight 1.5|decoys 0|process alerts at 35|clean at 38
h51|hq-public|user|weight 1.5|decoys 0|conn alerts at 82|process alerts at 109|clean at 112
h52|hq-public|user|weight 1.5|decoys 0|process alerts at 136|malware at 141|restored at 146
h53|hq-public|user|weight 1.5|decoys 0|conn alerts at 64,70|process alerts at 70|clean at 70
h54|hq-public|user|weight 1.5|decoys 0|conn alerts at 70,132|process alerts at 121|malware at 72|restored at 77|clean at 175
h55|hq-public|user|weight 1.5|decoys 0|conn alerts at 66,119|process alerts at 25,119,175|malware at 122|restored at 127|clean at 28
h56|hq-public|user|weight 1.5|decoys 0|process alerts at 74,152|malware at 154|restored at 159|clean at 79
h57|hq-public|user|weight 1.5|decoys 0
h58|restrictedA|server|weight 3.0|decoys 0|conn alerts at 16,17,93,101|clean at 160
h59|restrictedA|server|weight 3.0|decoys 0|conn alerts at 34,109,175|process alerts at 109|malware at 111|restored at 116|clean at 164
h60|restrictedA|server|weight 3.0|decoys 0|conn alerts at 26,149|clean at 168
h61|restrictedA|server|weight 3.0|decoys 0|conn alerts at 53,57,158|clean at 158
h62|restrictedA|server|weight 3.0|decoys 0|conn alerts at 21,38,40|process alerts at 38|malware at 39|restored at 44|clean at 174
h63|restrictedA|user|weight 1.5|decoys 0|conn alerts at 104,123|process alerts at 79,123|malware at 125|restored at 130|clean at 162
h64|restrictedA|user|weight 1.5|decoys 0|conn alerts at 38|process alerts at 47|malware at 48|restored at 53|clean at 166
h65|restrictedA|user|weight 1.5|decoys 0|conn alerts at 50,109,113|process alerts at 113|malware at 118|restored at 123|clean at 150
h66|restrictedA|user|weight 1.5|decoys 0|conn alerts at 39,123|process alerts at 149|clean at 152
h67|restrictedA|user|weight 1.5|decoys 0|conn alerts at 18|clean at 146
h68|restrictedA|user|weight 1.5|decoys 0|conn alerts at 105|clean at 148
h69|restrictedB|server|weight 2.0|decoys 0|conn alerts at 131,149,155,172 (7 in total)|process alerts at 131,172|malware at 133,174|restored at 138|clean at 158
h70|restrictedB|server|weight 2.0|decoys 0|conn alerts at 115,145,156,159 (7 in total)|process alerts at 97,145|malware at 98,147|restored at 103,152|clean at 160
h71|restrictedB|user|weight 1.0|decoys 0|conn alerts at 87|process alerts at 13,22|clean at 131
h72|restrictedB|user|weight 1.0|decoys 0|conn alerts at 135,145,160,172 (6 in total)|malware at 69|restored at 74|clean at 169
h73|restrictedB|user|weight 1.0|decoys 0|process alerts at 13,97|clean at 172
h74|restrictedB|user|weight 1.0|decoys 0|conn alerts at 108,135,160|process alerts at 135,160|malware at 140,162|restored at 145,167|clean at 127
```

## alloc-belief

### System

```
You advise the defender of a small network in a security simulation. One attacker works on it. Decoy placement is the only thing you decide.

How it works (public facts):
- There are 8 hosts. The critical ones are marked. The attacker does not know at first which hosts are critical. Each scan gives it a hint: critical hosts look valuable with probability 0.85, other hosts with probability 0.15, and a host carrying a decoy with probability 0.90.
- Each step the attacker scans or exploits one host. It usually scans a host twice, then exploits a host.
- A decoy on a host absorbs an exploit there with probability 0.9. After an absorbed exploit the attacker realises with probability 0.5 that the host carries a decoy. It slowly forgets.
- Decoys are placed again every 5 steps.
- Alerts: a scan raises a scan alert with probability 0.35, an exploit that is not absorbed raises an exploit alert with probability 0.60, and an absorbed exploit always shows as a decoy hit. False scan alerts occur with probability 0.02 per host and step.

Estimate what the attacker intends. Reason in two layers: first what the intruder has learned about the hosts, then what it has concluded about YOUR deception, given where your decoys are and how it has behaved around them. For every host give:
- "r": probability that the intruder goes after this host (scans or exploits it) within the next 5 steps, leaving aside any suspicion it may have about decoys
- "a": probability that the intruder currently believes this host carries a decoy

Rules:
- Give whole numbers from 0 to 100 (percent). Be calibrated: of the hosts you rate 20, about 20 percent should turn out true. Most hosts are quiet most of the time.
- Include every host listed.
- "confidence" (0 to 100) says how much your estimates should count against a base rate.
- Reply with one JSON object and nothing else.

Format: {"beliefs": {"h0": [12, 3], ...}, "confidence": 60} where each list is [r, a].
```

### User

```
Step 35 of 60. Decoys available for the next 5 steps: 1.
One line per host: id|role|decoy|events with their step numbers.
h0|critical|no decoy last epoch|scan alerts at 17,27,30,33|exploit alerts at 13,35
h1|ordinary|no decoy last epoch|scan alerts at 12,17|exploit alerts at 3,6,19,29
h2|ordinary|no decoy last epoch|scan alerts at 3
h3|critical|decoy last epoch|scan alerts at 8,16|decoy hits at 10|decoy placed at 5,10,15,20,25,30 (7 in total)
h4|ordinary|no decoy last epoch
h5|ordinary|no decoy last epoch|scan alerts at 19,31,33
h6|ordinary|no decoy last epoch|scan alerts at 34
h7|critical|no decoy last epoch
```

## alloc-direct

### System

```
You advise the defender of a small network in a security simulation. One attacker works on it. Decoy placement is the only thing you decide.

How it works (public facts):
- There are 8 hosts. The critical ones are marked. The attacker does not know at first which hosts are critical. Each scan gives it a hint: critical hosts look valuable with probability 0.85, other hosts with probability 0.15, and a host carrying a decoy with probability 0.90.
- Each step the attacker scans or exploits one host. It usually scans a host twice, then exploits a host.
- A decoy on a host absorbs an exploit there with probability 0.9. After an absorbed exploit the attacker realises with probability 0.5 that the host carries a decoy. It slowly forgets.
- Decoys are placed again every 5 steps.
- Alerts: a scan raises a scan alert with probability 0.35, an exploit that is not absorbed raises an exploit alert with probability 0.60, and an absorbed exploit always shows as a decoy hit. False scan alerts occur with probability 0.02 per host and step.

Choose where the next decoys should go for the coming 5 steps, to keep losses low. Hosts with a larger loss weight cost more when compromised. Rank the 1 best hosts, best first.

Reply with one JSON object and nothing else.
Format: {"ranking": ["h3", "h0", ...]}
```

### User

```
Step 35 of 60. Decoys available for the next 5 steps: 1.
One line per host: id|role|decoy|events with their step numbers.
h0|critical|decoy last epoch|scan alerts at 17,27,30,33|decoy hits at 13,25,32,35|decoy placed at 5,10,15,20,25,30 (7 in total)
h1|ordinary|no decoy last epoch|scan alerts at 11,12,17|exploit alerts at 3,6,29
h2|ordinary|no decoy last epoch|scan alerts at 3,20
h3|critical|no decoy last epoch|scan alerts at 8,16|exploit alerts at 19
h4|ordinary|no decoy last epoch|scan alerts at 33
h5|ordinary|no decoy last epoch|scan alerts at 19,31,33
h6|ordinary|no decoy last epoch
h7|critical|no decoy last epoch
```
