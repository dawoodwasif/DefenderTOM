# Example prompts (epoch 8 of a tuning episode)

## cage-belief

### System

```
You advise the defender of a segmented enterprise network in a security simulation. An intruder moves between zones. Decoy services are the only thing you decide.

How the network works (public facts):
- Time runs in steps. The intruder may know that a host exists without knowing its services. It must scan a host to map its services, and it then exploits one of the services on its map.
- A decoy service on a host catches exploits aimed at it: the exploit fails and raises a connection alert. A decoy helps only if it was running when the intruder scanned that host. A decoy added after the scan is not on the intruder's map.
- Restoring a host removes the intruder, wipes the host's decoys and voids the intruder's map of it. The intruder still knows the host exists and usually scans it again soon.
- An intruder can probe a host for deception. A probe finds each decoy with probability 0.5, mistakes an ordinary service for a decoy with probability 0.1, and raises no alert.
- Alerts: a fast scan raises a connection alert with probability 0.75, a slow scan 0.25. A successful exploit raises a process alert with probability 0.95. Ordinary users cause false alerts of both kinds, about one per hundred user actions.
- "malware" means the defender's own analysis confirmed a compromise at that step. "clean" means analysis found none.

Estimate what the intruder believes and intends. Reason in two layers: first what the intruder has learned about the hosts, then what it has concluded about YOUR deception, given where your decoys are and how it has behaved around them. For every host give:
- "r": probability that the intruder goes after this host (scans or exploits it) within the next 25 steps, leaving aside any suspicion it may have about decoys
- "m": probability that the intruder currently holds a service map of this host, that is, it believes it knows which services run there
- "a": probability that the intruder currently believes this host carries a decoy
Also give one number for the intruder as a whole, "acts": probability that its suspicion about decoys changes what it does, that is, it tends to stay away from hosts it suspects. If nothing it did tells you, answer 50.

Rules:
- Give whole numbers from 0 to 100 (percent). Be calibrated: of the hosts you rate 20, about 20 percent should turn out true.
- Include every host listed.
- "confidence" (0 to 100) says how much your estimates should count against a base rate.
- Reply with one JSON object and nothing else.

Format: {"beliefs": {"h0": [12, 5, 3], ...}, "acts": 50, "confidence": 60} where each list is [r, m, a].
```

### User

```
Step 175 of 500. Mission phase 2 of 3. Decoys available for the next 25 steps: 5.
One line per host: id|zone|type|loss weight|live decoys|events with their step numbers.
h0|hq-admin|server|weight 3.0|decoys 0
h1|hq-admin|server|weight 3.0|decoys 2|conn alerts at 51|decoy added at 32,155|clean at 54
h2|hq-admin|server|weight 3.0|decoys 0|conn alerts at 25|clean at 34
h3|hq-admin|server|weight 3.0|decoys 2|conn alerts at 116,119,136,150 (6 in total)|process alerts at 81|malware at 86|restored at 91|decoy added at 10,95,103|clean at 161
h4|hq-admin|server|weight 3.0|decoys 1|conn alerts at 113|decoy added at 127|clean at 117
h5|hq-admin|user|weight 1.5|decoys 0|conn alerts at 84|clean at 99
h6|hq-admin|user|weight 1.5|decoys 0|conn alerts at 89|process alerts at 118|malware at 56|restored at 61|clean at 121
h7|hq-admin|user|weight 1.5|decoys 0|process alerts at 130|clean at 133
h8|hq-admin|user|weight 1.5|decoys 1|decoy added at 52
h9|hq-admin|user|weight 1.5|decoys 0|conn alerts at 77,102|process alerts at 77|malware at 79|restored at 84|clean at 113
h10|hq-admin|user|weight 1.5|decoys 0
h11|hq-admin|user|weight 1.5|decoys 0|process alerts at 112|clean at 115
h12|hq-admin|user|weight 1.5|decoys 0
h13|hq-admin|user|weight 1.5|decoys 0|conn alerts at 77,81|clean at 123
h14|hq-admin|user|weight 1.5|decoys 0
h15|hq-office|server|weight 3.0|decoys 0
h16|hq-office|server|weight 3.0|decoys 1|conn alerts at 5,127|decoy added at 30|clean at 135
h17|hq-office|server|weight 3.0|decoys 0|conn alerts at 83|clean at 97
h18|hq-office|server|weight 3.0|decoys 0|conn alerts at 34|clean at 36
h19|hq-office|server|weight 3.0|decoys 2|decoy added at 8,105
h20|hq-office|server|weight 3.0|decoys 1|conn alerts at 103|decoy added at 153|clean at 109
h21|hq-office|user|weight 1.5|decoys 0
h22|hq-office|user|weight 1.5|decoys 0
h23|hq-office|user|weight 1.5|decoys 0
h24|operationalA|server|weight 5.5|decoys 3|conn alerts at 55,81,87|process alerts at 87|malware at 125|restored at 130|decoy added at 85,132,134,136 (5 in total)|clean at 161
h25|operationalA|server|weight 5.5|decoys 2|conn alerts at 46,78,96,163 (5 in total)|process alerts at 46,96|malware at 48,104|restored at 53,109|decoy added at 55,59,113,115 (5 in total)|clean at 165
h26|operationalA|user|weight 2.8|decoys 0|conn alerts at 49|clean at 147
h27|operationalA|user|weight 2.8|decoys 1|conn alerts at 22,39,100|process alerts at 6,39,135|malware at 41,138|restored at 46,143|decoy added at 57,153|clean at 117
h28|operationalA|user|weight 2.8|decoys 0|conn alerts at 54|clean at 149
h29|operationalA|user|weight 2.8|decoys 1|conn alerts at 40,53,97|process alerts at 70|malware at 72|restored at 77|decoy added at 35,81|clean at 167
h30|operationalA|user|weight 2.8|decoys 0|conn alerts at 123|clean at 123
h31|operationalA|user|weight 2.8|decoys 0|conn alerts at 77|process alerts at 154|clean at 157
h32|operationalA|user|weight 2.8|decoys 2|conn alerts at 23,58,90|process alerts at 58,152|malware at 61|restored at 66|decoy added at 27,83,159|clean at 155
h33|operationalA|user|weight 2.8|decoys 0|conn alerts at 19|process alerts at 69,108|clean at 163
h34|operationalA|user|weight 2.8|decoys 0|conn alerts at 58,87,96,105 (6 in total)|process alerts at 168|malware at 97,169|restored at 102,175|decoy added at 15|clean at 121
h35|operationalB|server|weight 5.5|decoys 0|conn alerts at 78,158|clean at 168
h36|operationalB|user|weight 2.8|decoys 0
h37|operationalB|user|weight 2.8|decoys 0|conn alerts at 96,138,159,171 (5 in total)|process alerts at 96,159|malware at 13,98,161|restored at 18,103,166|clean at 174
h38|operationalB|user|weight 2.8|decoys 0|conn alerts at 15|process alerts at 137|clean at 140
h39|operationalB|user|weight 2.8|decoys 0|conn alerts at 38,96|clean at 155
h40|operationalB|user|weight 2.8|decoys 0|conn alerts at 70,151|process alerts at 57,79,131|malware at 60,133|restored at 65,138|clean at 153
h41|operationalB|user|weight 2.8|decoys 0|process alerts at 19,86,137,175|malware at 89,142|restored at 94,147|clean at 117
h42|operationalB|user|weight 2.8|decoys 0|process alerts at 48|clean at 159
h43|operationalB|user|weight 2.8|decoys 0|conn alerts at 13,159|clean at 170
h44|hq-public|server|weight 3.0|decoys 0|conn alerts at 62|clean at 65
h45|hq-public|server|weight 3.0|decoys 2|conn alerts at 100,133|decoy added at 28,129|clean at 137
h46|hq-public|server|weight 3.0|decoys 1|decoy added at 157
h47|hq-public|server|weight 3.0|decoys 0|conn alerts at 169|clean at 171
h48|hq-public|user|weight 1.5|decoys 0
h49|hq-public|user|weight 1.5|decoys 0
h50|hq-public|user|weight 1.5|decoys 1|decoy added at 77
h51|hq-public|user|weight 1.5|decoys 0
h52|hq-public|user|weight 1.5|decoys 0|conn alerts at 151|process alerts at 156|clean at 159
h53|hq-public|user|weight 1.5|decoys 0|process alerts at 105,128|clean at 131
h54|hq-public|user|weight 1.5|decoys 0
h55|hq-public|user|weight 1.5|decoys 0
h56|hq-public|user|weight 1.5|decoys 0|process alerts at 86|clean at 93
h57|hq-public|user|weight 1.5|decoys 0|conn alerts at 132|clean at 141
h58|restrictedA|server|weight 3.0|decoys 1|conn alerts at 55,64,105,134 (5 in total)|process alerts at 64|malware at 67|restored at 72|decoy added at 55,103|clean at 168
h59|restrictedA|server|weight 3.0|decoys 0|conn alerts at 84,123,157|clean at 159
h60|restrictedA|server|weight 3.0|decoys 0
h61|restrictedA|server|weight 3.0|decoys 0|conn alerts at 22,87,108|clean at 174
h62|restrictedA|server|weight 3.0|decoys 0|conn alerts at 124,125|process alerts at 124|malware at 127|restored at 132|clean at 148
h63|restrictedA|user|weight 1.5|decoys 0|conn alerts at 51|clean at 115
h64|restrictedA|user|weight 1.5|decoys 0|conn alerts at 77|process alerts at 77,131|malware at 81|restored at 86|clean at 134
h65|restrictedA|user|weight 1.5|decoys 0
h66|restrictedA|user|weight 1.5|decoys 0|conn alerts at 52|process alerts at 24,79|clean at 121
h67|restrictedA|user|weight 1.5|decoys 0|conn alerts at 77,124,150,158 (6 in total)|process alerts at 36,158|malware at 74,161|restored at 79,166|clean at 138
h68|restrictedA|user|weight 1.5|decoys 0|conn alerts at 65,73,150|process alerts at 73,150|malware at 90,152|restored at 95,157|clean at 142
h69|restrictedB|server|weight 2.0|decoys 0|conn alerts at 63,72,84,148 (5 in total)|process alerts at 72|malware at 76|restored at 81|clean at 169
h70|restrictedB|server|weight 2.0|decoys 0|conn alerts at 103,105,127,130 (7 in total)|process alerts at 90,103|malware at 92,106|restored at 97,111|clean at 163
h71|restrictedB|user|weight 1.0|decoys 0|conn alerts at 99|process alerts at 66|malware at 69|restored at 74|clean at 157
h72|restrictedB|user|weight 1.0|decoys 0|conn alerts at 90,103,131,168 (6 in total)|process alerts at 55,168|malware at 99,172|restored at 104|clean at 165
h73|restrictedB|user|weight 1.0|decoys 0|process alerts at 13,151|clean at 167
h74|restrictedB|user|weight 1.0|decoys 0|conn alerts at 60,76,140,172|process alerts at 76,172|malware at 83|restored at 88|clean at 159
```

## cage-direct

### System

```
You advise the defender of a segmented enterprise network in a security simulation. An intruder moves between zones. Decoy services are the only thing you decide.

How the network works (public facts):
- Time runs in steps. The intruder may know that a host exists without knowing its services. It must scan a host to map its services, and it then exploits one of the services on its map.
- A decoy service on a host catches exploits aimed at it: the exploit fails and raises a connection alert. A decoy helps only if it was running when the intruder scanned that host. A decoy added after the scan is not on the intruder's map.
- Restoring a host removes the intruder, wipes the host's decoys and voids the intruder's map of it. The intruder still knows the host exists and usually scans it again soon.
- An intruder can probe a host for deception. A probe finds each decoy with probability 0.5, mistakes an ordinary service for a decoy with probability 0.1, and raises no alert.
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
Also give one number for the intruder as a whole, "acts": probability that its suspicion about decoys changes what it does, that is, it tends to stay away from hosts it suspects. If nothing it did tells you, answer 50.

Rules:
- Give whole numbers from 0 to 100 (percent). Be calibrated: of the hosts you rate 20, about 20 percent should turn out true.
- Include every host listed.
- "confidence" (0 to 100) says how much your estimates should count against a base rate.
- Reply with one JSON object and nothing else.

Format: {"beliefs": {"h0": [12, 3], ...}, "acts": 50, "confidence": 60} where each list is [r, a].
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
