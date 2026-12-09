# Qualitative error analysis on the test set

Concrete examples behind the numbers of the final evaluation. All examples are taken from the raw predictions saved on the test set (no model reloaded), and the per-entity categorization matches the aggregate error breakdown, by construction and by a runtime check. The matrices and tables use the best seed of each model, the one selected on the dev set.

Context markers: ⟦TYPE: …⟧ is the gold span, ⟨TYPE: …⟩ is the predicted span. When they overlap (boundary error) both appear, nested.

## RoBERTa-base (best seed 1024)

### 'type' errors: 8 examples

- **doc 3**: gold **MALWARE** "TokyoX" [0, 0] · pred **GROUP** "TokyoX" [0, 0]
  - _type: exact span, gold MALWARE predicted GROUP_
  - context: ⟨GROUP: ⟦MALWARE: TokyoX⟧⟩: DLL side-loading an unknown artifact (Part 2) January 12, 2022 As we mentioned in [the previous post] (https: / / lab52.
- **doc 3**: gold **MALWARE** "TokyoX" [79, 79] · pred **GROUP** "TokyoX" [79, 79]
  - _type: exact span, gold MALWARE predicted GROUP_
  - context: lacking further information, we have not been able to identify it as a known threat. Thus, for the moment, we will keep referring to it as ⟨GROUP: ⟦MALWARE: TokyoX⟧⟩. This threat can only be found in memory, since it is encrypted on disk and its loading is performed as described in the previous post.
- **doc 4**: gold **GROUP** "CloudFall" [0, 0] · pred **MALWARE** "CloudFall" [0, 0]
  - _type: exact span, gold GROUP predicted MALWARE_
  - context: ⟨MALWARE: ⟦GROUP: CloudFall⟧⟩ Targets Researchers and Scientists Invited to International Military Conferences in Central Asia and Eastern Europe September 09, 2021 In August 2021, Zscaler ThreatLabz identified several malicious Microsoft Word
- **doc 4**: gold **GROUP** "CloudFall" [143, 143] · pred **MALWARE** "CloudFall" [143, 143]
  - _type: exact span, gold GROUP predicted MALWARE_
  - context: In the remainder of this blog, we'll share the technical details of the attack as well as threat attribution. We have named this threat actor ⟨MALWARE: ⟦GROUP: CloudFall⟧⟩ based on the network infrastructure used by them. There is also a strong overlap between this threat actor and the CloudAtlas APT group.
- **doc 4**: gold **GROUP** "CloudAtlas" [605, 605] · pred **ORG** "CloudAtlas" [605, 605]
  - _type: exact span, gold GROUP predicted ORG_
  - context: CloudAtlas APT has targeted users in Central Asia and Eastern Europe in the past with documents sent in spear-phishing emails and downloaded remote templates. ⟨ORG: ⟦GROUP: CloudAtlas⟧⟩ has also abused legitimate cloud-based services, such as CloudMe, in the past and used domain names that spoof legitimate Microsoft services. The tactics, techniques, and
- **doc 6**: gold **GROUP** "ShinyHunters" [7, 7] · pred **MALWARE** "ShinyHunters" [7, 7]
  - _type: exact span, gold GROUP predicted MALWARE_
  - context: Here's how to guard your enterprise against ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩ Aug 23, 2021 There is a group in the cybercriminal underground that is trying to collect troves of enterprise data the same way that millions of gamers collect Pokémon
- **doc 6**: gold **GROUP** "ShinyHunters" [53, 53] · pred **MALWARE** "ShinyHunters" [53, 53]
  - _type: exact span, gold GROUP predicted MALWARE_
  - context: to collect troves of enterprise data the same way that millions of gamers collect Pokémon. Since surfacing in April 2020, the group — which refers to itself as ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩ — has been behind some of the most notable data breaches that have been made public. Those include breaches of [Microsoft ’ s GitHub account] (https
- **doc 6**: gold **GROUP** "ShinyHunters" [239, 239] · pred **MALWARE** "ShinyHunters" [239, 239]
  - _type: exact span, gold GROUP predicted MALWARE_
  - context: identifiable information that it took from telecom giant AT & T. With figures estimating the average data breach this year is approximately $4.4 million, we can estimate that ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩ has cost companies tens of millions of dollars in damages this year. Primarily operating on Raid Forums, the collective ’ s moniker and motivation can partly be derived

### 'boundary' errors: 8 examples

- **doc 0**: gold **MALWARE** "Trickbot." [1235, 1236] · pred **MALWARE** "Trickbot" [1235, 1235]
  - _boundary: loses 1 word(s) on the right_
  - context: Finally, the file is renamed from application1 \ _ form.pdf to support.exe and executed. Here, support.exe is ⟨MALWARE: ⟦MALWARE: Trickbot⟩ .⟧!
- **doc 0**: gold **MALWARE** "Trickbot |" [1948, 1949] · pred **MALWARE** "Trickbot" [1948, 1948]
  - _boundary: loses 1 word(s) on the right_
  - context: / dll / assistant.php blomsterhuset-villaflora.dk / assistant.php d15k2d11r6t6rl.cloudfront.net / public / users / beefree * * C & C: * * | Domain | Payload | | jolantagraban.pl | ⟨MALWARE: ⟦MALWARE: Trickbot⟩ |⟧ | glareestradad.com | BazarLoader | | francopublicg.com | BazarLoader |
- **doc 3**: gold **ORG** "Lab52" [1568, 1568] · pred **ORG** "Lab52 ’" [1568, 1569]
  - _boundary: adds 1 word(s) on the right_
  - context: | 382b3d3bb1be4f14dbc1e82a34946a52795288867ed86c6c43e4f981729be4fc | Dll | | 3493331e8f6151a37a48d11243e0fa32e756e8ca78a454912630865b48a43693 | TokyoX ciphered | | 6370aa86e4bd2079913553bf34a5fe983b54d4907d168b278d6fe3caaf278d13 | Zip File | | 31.192.107 [.] 187: 443 | C2 | Customers with ⟨ORG: ⟦ORG: Lab52⟧ ’⟩ s APT intelligence private feed service already have more tools and means of detection for this campaign. In case of having threat hunting service or being client of
- **doc 3**: gold **ORG** "Lab52" [1615, 1615] · pred **ORG** "Lab52 ’" [1615, 1616]
  - _boundary: adds 1 word(s) on the right_
  - context: In case of having threat hunting service or being client of S2Grupo CERT, this intelligence has already been applied. If you need more information about ⟨ORG: ⟦ORG: Lab52⟧ ’⟩ s private APT intelligence feed service, you can contact us through the [following link] (https: / / lab52. io / contact)
- **doc 4**: gold **GROUP** "CloudAtlas APT" [165, 166] · pred **ORG** "CloudAtlas" [165, 165]
  - _boundary: loses 1 word(s) on the right_
  - context: We have named this threat actor CloudFall based on the network infrastructure used by them. There is also a strong overlap between this threat actor and the ⟨ORG: ⟦GROUP: CloudAtlas⟩ APT⟧ group. We will explain this in more detail in the threat attribution section of the blog.
- **doc 4**: gold **GROUP** "CloudAtlas APT" [575, 576] · pred **ORG** "CloudAtlas" [575, 575]
  - _boundary: loses 1 word(s) on the right_
  - context: in the eastern part of the world. By combining all of the above observations, we can say with a moderate confidence level that there is an overlap with ⟨ORG: ⟦GROUP: CloudAtlas⟩ APT⟧ threat actor. CloudAtlas APT has targeted users in Central Asia and Eastern Europe in the past with documents sent in spear-phishing emails and downloaded remote templates.
- **doc 4**: gold **GROUP** "CloudAtlas APT" [580, 581] · pred **ORG** "CloudAtlas" [580, 580]
  - _boundary: loses 1 word(s) on the right_
  - context: By combining all of the above observations, we can say with a moderate confidence level that there is an overlap with CloudAtlas APT threat actor. ⟨ORG: ⟦GROUP: CloudAtlas⟩ APT⟧ has targeted users in Central Asia and Eastern Europe in the past with documents sent in spear-phishing emails and downloaded remote templates. CloudAtlas has also abused legitimate cloud-based services
- **doc 4**: gold **ORG** "German Federal Foreign Office." [723, 727] · pred **ORG** "German Federal Foreign Office" [723, 726]
  - _boundary: loses 1 word(s) on the right_
  - context: completed in the MS Office Word application. For the document with MD5 hash: 4cf8b660a79fc1b7cc4ea6422a02347d, seen in Figure 1, the cover image is the logo of the ⟨ORG: ⟦ORG: German Federal Foreign Office⟩ .⟧!

### 'missed' errors: 8 examples

- **doc 2**: gold **MALWARE** "KPOT" [580, 580]
  - _missed: gold MALWARE with no overlapping prediction_
  - context: anti-malware products. In October 2020, a known account on a well-known cybercrime forum linked to the REvil ransomware gang placed a bid for the source code to the ⟦MALWARE: KPOT⟧ info stealer. While Intel 471 cannot definitively say that the code was awarded to the account, it was the only bid placed and the auction was closed shortly
- **doc 3**: gold **MALWARE** "PlugX" [1378, 1378]
  - _missed: gold MALWARE with no overlapping prediction_
  - context: fact of removing the MZ characters from the beginning of the binary and replacing them with another string. This last characteristic is very common in APT groups that use ⟦MALWARE: PlugX⟧ as the main threat, where instead of using “ tokyo ” to replace MZ, they usually add “ plug ” at the beginning, which has motivated the
- **doc 3**: gold **MALWARE** "PlugX" [1425, 1425]
  - _missed: gold MALWARE with no overlapping prediction_
  - context: they usually add “ plug ” at the beginning, which has motivated the name of the threat. All of this explains [the attribution of this hash to ⟦MALWARE: PlugX⟧] (https: / / www.virustotal.com / gui / file / 382b3d3bb1be4f14dbc1e82a34946a52795288867ed86c6c43e4f981729be4fc / detection) by some antivirus engines, although as it has been observed in the post
- **doc 3**: gold **MALWARE** "plugx" [1471, 1471]
  - _missed: gold MALWARE with no overlapping prediction_
  - context: ) by some antivirus engines, although as it has been observed in the post, it is a somewhat smaller threat, which is not developed in Delphi as ⟦MALWARE: plugx⟧ and that keeps a greater resemblance to HttpBrowser in terms of capabilities. However, HttpBrowser does not share code or style of command codes with this sample, so
- **doc 4**: gold **LOC** "Eastern Europe" [53, 54]
  - _missed: gold LOC with no overlapping prediction_
  - context: , Zscaler ThreatLabz identified several malicious Microsoft Word documents which used a multi-stage attack-chain abusing Cloudflare Workers and features of MS Office Word to target users in Central Asia and ⟦LOC: Eastern Europe⟧. Based on the social engineering lures used in the decoy content, we conclude with a moderate confidence level that the targets of this campaign were scientists and researchers
- **doc 4**: gold **GROUP** "CloudFall" [753, 753]
  - _missed: gold GROUP with no overlapping prediction_
  - context: ! [Figure 1] (/ cdn-cgi / image / format = auto / sites / default / files / images / blogs / ⟦GROUP: CloudFall⟧ / Picture% 201. png) * Figure 1: Cover image displayed in Stage - 1 document * All the cover images of the remaining documents are shared in Appendix I.
- **doc 4**: gold **GROUP** "CloudFall" [843, 843]
  - _missed: gold GROUP with no overlapping prediction_
  - context: ! [Figure 2] (/ cdn-cgi / image / format = auto / sites / default / files / images / blogs / ⟦GROUP: CloudFall⟧ / Picture% 202. png) * Figure 2: Text present inside the document behind the cover image * The text displayed contains information about the International Conference
- **doc 4**: gold **GROUP** "CloudFall" [1063, 1063]
  - _missed: gold GROUP with no overlapping prediction_
  - context: * Variant #1 * *! [Figure 3] (/ cdn-cgi / image / format = auto / sites / default / files / images / blogs / ⟦GROUP: CloudFall⟧ / Picture% 203. jpg) * Figure 3: Attack-chain of first variant * # # # * * Technical analysis * * In this section, we

### 'spurious' errors: 8 examples

- **doc 0**: pred **MALWARE** "LNK" [192, 192]
  - _spurious: no gold entity overlaps the predicted MALWARE span_
  - context: * * Key Points: * * 1. Script and ⟨MALWARE: LNK⟩ files added evasion techniques to leverage Malware threats. 2.
- **doc 0**: pred **MALWARE** "LNK" [998, 998]
  - _spurious: no gold entity overlaps the predicted MALWARE span_
  - context: 4b-Fre1xpoiUtL5H7m2v9LodTMT6rUlxJk47Vzj5Qr8937mmYNZcpAFhc3eSE7G4 = s0) * * * * Fig8: Zscaler Cloud Sandbox detection of Javascript Downloader * * * Trickbot spreading through LNK files * * Windows LNK (⟨MALWARE: LNK⟩) extensions are usually seen by users as shortcuts, and we have frequently observed cybercriminals using LNK files to download malicious files such as Trickbot. Trickbot hides the
- **doc 0**: pred **MALWARE** "LNK" [1132, 1132]
  - _spurious: no gold entity overlaps the predicted MALWARE span_
  - context: [Final LNK] (https: / / lh5. googleusercontent.com / 4kBHshm7MehqLjYwXNYH0ZgKdBB7cL9opZy_rDH_VnGSZFe9ZFaP1YlMa3oHUgF0HgAyEyblS5inBGyXMoiQiNQzrKX6NQf8yU7H0uFkd06oIoBs6WGyScV0QYt6WxjkqSV7x8Lp = s0) * Fig9: Code embedded in the properties section of ⟨MALWARE: LNK⟩ * *! [] (https: / / lh4.
- **doc 0**: pred **MALWARE** "LNK" [1161, 1161]
  - _spurious: no gold entity overlaps the predicted MALWARE span_
  - context: googleusercontent.com / vOdC1AvGcwl5R0yWgxF0P2fs822HQa2DpWSq9WSuP6GKMvrefyf2Y5KgAAPL5ADyrIeNBYGnY8IJpn38vtffaafRHoydCCxlm_o0FFihhsDamJ3E7fttitbQmd2pitL2tYvt3kg1 = s0) * * * Downloading Trickbot: * * 1. ⟨MALWARE: LNK⟩ downloads the file from 45.148.121.227 / images / readytunes.png using a silent argument so that the user is not able to see any error message or progress action. 2.
- **doc 0**: pred **MALWARE** "LNK" [1267, 1267]
  - _spurious: no gold entity overlaps the predicted MALWARE span_
  - context: [Lnk Sandbox] (https: / / lh3. googleusercontent.com / POlp0exS7G-TbRAn2 _ fHtTv6YAXBX4sKVtD39q_hVQN1D _ 61MDR1CnjGcjJBPzp_VLKOK0IWGJhJKcgEJvLHi6duWKt0jDUaagZJYNcjvVWSoi-iROG5L5N2vS3CLGJ13xKaVA8L = s0) * Fig10: Zscaler Cloud Sandbox detection of ⟨MALWARE: LNK⟩ Downloader * * * BazarLoader spreading through Office attachments * * This is one of the other techniques used in [TA551 APT] (https: / / malware.news
- **doc 0**: pred **GROUP** "TA551" [1289, 1289]
  - _spurious: no gold entity overlaps the predicted GROUP span_
  - context: * Fig10: Zscaler Cloud Sandbox detection of LNK Downloader * * * BazarLoader spreading through Office attachments * * This is one of the other techniques used in [⟨GROUP: TA551⟩ APT] (https: / / malware.news / t / continuously-changing-malicious-word-macro-being-distributed-trend-of-ta551 - 2 / 53142) aka Shathak. Malicious office documents drop the HTA file to * *
- **doc 0**: pred **MALWARE** "Shathak" [1308, 1308]
  - _spurious: no gold entity overlaps the predicted MALWARE span_
  - context: * This is one of the other techniques used in [TA551 APT] (https: / / malware.news / t / continuously-changing-malicious-word-macro-being-distributed-trend-of-ta551 - 2 / 53142) aka ⟨MALWARE: Shathak⟩. Malicious office documents drop the HTA file to * * “ C \ ProgramData \ sda.HTA ” * *.
- **doc 1**: pred **ORG** "Pastebin" [603, 603]
  - _spurious: no gold entity overlaps the predicted ORG span_
  - context: , plus another two extra in the registry and in the programmed tasks of the system, causing that in each reboot, there are 4 scripts being downloaded from ⟨ORG: Pastebin⟩ and executed on the computer. The execution of each of the 4 scripts is preceded by one of the following identifiers “ * * id1 * *, *

## SecureBERT (best seed 42)

### 'type' errors: 8 examples

- **doc 5**: gold **GROUP** "OilRig" [599, 599] · pred **MALWARE** "OilRig" [599, 599]
  - _type: exact span, gold GROUP predicted MALWARE_
  - context: [Iran-linked threat actor group * APT34 *] (https: / / quointelligence.eu / 2020 / 12 / cyber-security-trends-in - 2021 /) (also known as * ⟨MALWARE: ⟦GROUP: OilRig⟧⟩ *) evolving tactics using DNS-over-HTTPS (DoH) as a channel for data exfiltration through an open-source tool. The evolution was first discovered in May 2020, when
- **doc 6**: gold **GROUP** "ShinyHunters" [609, 609] · pred **MALWARE** "ShinyHunters" [609, 609]
  - _type: exact span, gold GROUP predicted MALWARE_
  - context: However, tracking actors like this are crucial to preventing your enterprise from being hit with such an attack. The information ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩ gathers is often turned around and sold on the same underground marketplaces where ransomware actors use it to launch their own attacks. If enterprises can move to detect activity
- **doc 6**: gold **GROUP** "ShinyHunters" [641, 641] · pred **MALWARE** "ShinyHunters" [641, 641]
  - _type: exact span, gold GROUP predicted MALWARE_
  - context: is often turned around and sold on the same underground marketplaces where ransomware actors use it to launch their own attacks. If enterprises can move to detect activity like ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩, they in turn can stop ransomware attacks before they are ever launched. * * APPENDIX: * * * * MITRE ATT & CK Techniques * * *
- **doc 14**: gold **ORG** "Mossad" [1125, 1125] · pred **LOC** "Mossad" [1125, 1125]
  - _type: exact span, gold ORG predicted LOC_
  - context: — I ’ ve never revealed its name before and it ’ s never been mentioned directly in the media, but it does exist — we ’ re like ⟨LOC: ⟦ORG: Mossad⟧⟩ (we are few and aren ’ t hiring). It ’ s Groove whom the babuk ransomware needs to thank for its fame.
- **doc 14**: gold **MALWARE** "Babuk" [2438, 2438] · pred **GROUP** "Babuk" [2438, 2438]
  - _type: exact span, gold MALWARE predicted GROUP_
  - context: The group ’ s comparison to Mossad is extremely doubtful at best, given the drama that has publicly played out. Groove claims several of ⟨GROUP: ⟦MALWARE: Babuk⟧⟩ ’ s victims, including the Metropolitan Police Department, brought them a lot of attention. The several mentions to Babuk isn ’ t by mistake: we have
- **doc 14**: gold **MALWARE** "Babuk" [2460, 2460] · pred **GROUP** "Babuk" [2460, 2460]
  - _type: exact span, gold MALWARE predicted GROUP_
  - context: Groove claims several of Babuk ’ s victims, including the Metropolitan Police Department, brought them a lot of attention. The several mentions to ⟨GROUP: ⟦MALWARE: Babuk⟧⟩ isn ’ t by mistake: we have evidence the two groups also have connections, which we ’ ve pieced together from examining the behavior of — and particularly
- **doc 14**: gold **MALWARE** "Babuk" [2621, 2621] · pred **GROUP** "Babuk" [2621, 2621]
  - _type: exact span, gold MALWARE predicted GROUP_
  - context: / news / security / babuk-ransomware-is-back-uses-new-version-on-corporate-networks /) the builder for the old versions of its ransomware as it pivoted to a new one for themselves. The attention that ⟨GROUP: ⟦MALWARE: Babuk⟧⟩ drew by hacking and extorting the Metropolitan Police Department meant their brand name became widely known. It also meant that more firms and agencies were interested in finding out
- **doc 14**: gold **MALWARE** "Babuk" [3558, 3558] · pred **GROUP** "Babuk" [3558, 3558]
  - _type: exact span, gold MALWARE predicted GROUP_
  - context: / sysinternals / downloads / psexec) to launch the ransomware. # # # Linking Groove to Babuk and BlackMatter As discussed above, there was a fallout within ⟨GROUP: ⟦MALWARE: Babuk⟧⟩. From that fallout, a part of the group stayed together to form Groove.

### 'boundary' errors: 8 examples

- **doc 0**: gold **MALWARE** "Trickbot." [1235, 1236] · pred **MALWARE** "Trickbot" [1235, 1235]
  - _boundary: loses 1 word(s) on the right_
  - context: Finally, the file is renamed from application1 \ _ form.pdf to support.exe and executed. Here, support.exe is ⟨MALWARE: ⟦MALWARE: Trickbot⟩ .⟧!
- **doc 0**: gold **MALWARE** "Trickbot |" [1948, 1949] · pred **MALWARE** "Trickbot" [1948, 1948]
  - _boundary: loses 1 word(s) on the right_
  - context: / dll / assistant.php blomsterhuset-villaflora.dk / assistant.php d15k2d11r6t6rl.cloudfront.net / public / users / beefree * * C & C: * * | Domain | Payload | | jolantagraban.pl | ⟨MALWARE: ⟦MALWARE: Trickbot⟩ |⟧ | glareestradad.com | BazarLoader | | francopublicg.com | BazarLoader |
- **doc 2**: gold **MALWARE** "Cobalt Strike" [318, 319] · pred **MALWARE** "Cobalt" [318, 318]
  - _boundary: loses 1 word(s) on the right_
  - context: Intercept data entered into forms in the browser and send them to a malware control server (data exfiltration) * Install other software for malicious use, such as ⟨MALWARE: ⟦MALWARE: Cobalt⟩ Strike⟧ (for lateral movement) * Perform distributed denial of service (DDoS) attacks against different resources, such as a domain or IP address (website downtime)
- **doc 2**: gold **MALWARE** "Cobalt Strike" [318, 319] · pred **MALWARE** "Strike" [319, 319]
  - _boundary: loses 1 word(s) on the left_
  - context: Intercept data entered into forms in the browser and send them to a malware control server (data exfiltration) * Install other software for malicious use, such as ⟦MALWARE: Cobalt ⟨MALWARE: Strike⟧⟩ (for lateral movement) * Perform distributed denial of service (DDoS) attacks against different resources, such as a domain or IP address (website downtime)
- **doc 4**: gold **LOC** "Central Asia" [11, 12] · pred **LOC** "Central" [11, 11]
  - _boundary: loses 1 word(s) on the right_
  - context: CloudFall Targets Researchers and Scientists Invited to International Military Conferences in ⟨LOC: ⟦LOC: Central⟩ Asia⟧ and Eastern Europe September 09, 2021 In August 2021, Zscaler ThreatLabz identified several malicious Microsoft Word documents which used a multi-stage attack-chain abusing Cloudflare Workers and features of
- **doc 4**: gold **LOC** "Central Asia" [11, 12] · pred **LOC** "Asia" [12, 12]
  - _boundary: loses 1 word(s) on the left_
  - context: CloudFall Targets Researchers and Scientists Invited to International Military Conferences in ⟦LOC: Central ⟨LOC: Asia⟧⟩ and Eastern Europe September 09, 2021 In August 2021, Zscaler ThreatLabz identified several malicious Microsoft Word documents which used a multi-stage attack-chain abusing Cloudflare Workers and features of
- **doc 4**: gold **LOC** "Eastern Europe" [14, 15] · pred **LOC** "Eastern" [14, 14]
  - _boundary: loses 1 word(s) on the right_
  - context: CloudFall Targets Researchers and Scientists Invited to International Military Conferences in Central Asia and ⟨LOC: ⟦LOC: Eastern⟩ Europe⟧ September 09, 2021 In August 2021, Zscaler ThreatLabz identified several malicious Microsoft Word documents which used a multi-stage attack-chain abusing Cloudflare Workers and features of MS Office Word
- **doc 4**: gold **LOC** "Eastern Europe" [14, 15] · pred **LOC** "Europe" [15, 15]
  - _boundary: loses 1 word(s) on the left_
  - context: CloudFall Targets Researchers and Scientists Invited to International Military Conferences in Central Asia and ⟦LOC: Eastern ⟨LOC: Europe⟧⟩ September 09, 2021 In August 2021, Zscaler ThreatLabz identified several malicious Microsoft Word documents which used a multi-stage attack-chain abusing Cloudflare Workers and features of MS Office Word

### 'missed' errors: 8 examples

- **doc 1**: gold **ORG** "MS" [1054, 1054]
  - _missed: gold ORG with no overlapping prediction_
  - context: Net and without obfuscation whose only purpose is to drop in the system a. vbs file that disables a large number of system security policies, including those of Windows Defender and ⟦ORG: MS⟧ Office. *!
- **doc 3**: gold **MALWARE** "plugx" [1471, 1471]
  - _missed: gold MALWARE with no overlapping prediction_
  - context: ) by some antivirus engines, although as it has been observed in the post, it is a somewhat smaller threat, which is not developed in Delphi as ⟦MALWARE: plugx⟧ and that keeps a greater resemblance to HttpBrowser in terms of capabilities. However, HttpBrowser does not share code or style of command codes with this sample, so
- **doc 3**: gold **MALWARE** "HttpBrowser" [1487, 1487]
  - _missed: gold MALWARE with no overlapping prediction_
  - context: it is a somewhat smaller threat, which is not developed in Delphi as plugx and that keeps a greater resemblance to HttpBrowser in terms of capabilities. However, ⟦MALWARE: HttpBrowser⟧ does not share code or style of command codes with this sample, so it is most likely a different tool for the first infection stage. | aftdoslma |
- **doc 3**: gold **MALWARE** "TokyoX" [1546, 1546]
  - _missed: gold MALWARE with no overlapping prediction_
  - context: aftdoslma | Mutex | | C: \ Users \ Public \ Z46F4501 - F44G - 4DLS-AV8E - 4E4DFDY918FG-DL5F102TVSFG7 | Path | | 382b3d3bb1be4f14dbc1e82a34946a52795288867ed86c6c43e4f981729be4fc | Dll | | 3493331e8f6151a37a48d11243e0fa32e756e8ca78a454912630865b48a43693 | ⟦MALWARE: TokyoX⟧ ciphered | | 6370aa86e4bd2079913553bf34a5fe983b54d4907d168b278d6fe3caaf278d13 | Zip File | | 31.192.107 [.] 187: 443 | C2 | Customers with Lab52 ’ s APT intelligence private feed service already
- **doc 3**: gold **ORG** "S2Grupo" [1599, 1599]
  - _missed: gold ORG with no overlapping prediction_
  - context: ’ s APT intelligence private feed service already have more tools and means of detection for this campaign. In case of having threat hunting service or being client of ⟦ORG: S2Grupo⟧ CERT, this intelligence has already been applied. If you need more information about Lab52 ’ s private APT intelligence feed service, you can contact us through the
- **doc 4**: gold **GROUP** "CloudFall" [143, 143]
  - _missed: gold GROUP with no overlapping prediction_
  - context: In the remainder of this blog, we'll share the technical details of the attack as well as threat attribution. We have named this threat actor ⟦GROUP: CloudFall⟧ based on the network infrastructure used by them. There is also a strong overlap between this threat actor and the CloudAtlas APT group.
- **doc 4**: gold **GROUP** "CloudFall" [753, 753]
  - _missed: gold GROUP with no overlapping prediction_
  - context: ! [Figure 1] (/ cdn-cgi / image / format = auto / sites / default / files / images / blogs / ⟦GROUP: CloudFall⟧ / Picture% 201. png) * Figure 1: Cover image displayed in Stage - 1 document * All the cover images of the remaining documents are shared in Appendix I.
- **doc 4**: gold **GROUP** "CloudFall" [843, 843]
  - _missed: gold GROUP with no overlapping prediction_
  - context: ! [Figure 2] (/ cdn-cgi / image / format = auto / sites / default / files / images / blogs / ⟦GROUP: CloudFall⟧ / Picture% 202. png) * Figure 2: Text present inside the document behind the cover image * The text displayed contains information about the International Conference

### 'spurious' errors: 8 examples

- **doc 0**: pred **GROUP** "TA551" [1289, 1289]
  - _spurious: no gold entity overlaps the predicted GROUP span_
  - context: * Fig10: Zscaler Cloud Sandbox detection of LNK Downloader * * * BazarLoader spreading through Office attachments * * This is one of the other techniques used in [⟨GROUP: TA551⟩ APT] (https: / / malware.news / t / continuously-changing-malicious-word-macro-being-distributed-trend-of-ta551 - 2 / 53142) aka Shathak. Malicious office documents drop the HTA file to * *
- **doc 0**: pred **GROUP** "APT" [1290, 1290]
  - _spurious: no gold entity overlaps the predicted GROUP span_
  - context: Fig10: Zscaler Cloud Sandbox detection of LNK Downloader * * * BazarLoader spreading through Office attachments * * This is one of the other techniques used in [TA551 ⟨GROUP: APT⟩] (https: / / malware.news / t / continuously-changing-malicious-word-macro-being-distributed-trend-of-ta551 - 2 / 53142) aka Shathak. Malicious office documents drop the HTA file to * * “
- **doc 0**: pred **MALWARE** "Shathak" [1308, 1308]
  - _spurious: no gold entity overlaps the predicted MALWARE span_
  - context: * This is one of the other techniques used in [TA551 APT] (https: / / malware.news / t / continuously-changing-malicious-word-macro-being-distributed-trend-of-ta551 - 2 / 53142) aka ⟨MALWARE: Shathak⟩. Malicious office documents drop the HTA file to * * “ C \ ProgramData \ sda.HTA ” * *.
- **doc 4**: pred **ORG** "Zscaler" [24, 24]
  - _spurious: no gold entity overlaps the predicted ORG span_
  - context: CloudFall Targets Researchers and Scientists Invited to International Military Conferences in Central Asia and Eastern Europe September 09, 2021 In August 2021, ⟨ORG: Zscaler⟩ ThreatLabz identified several malicious Microsoft Word documents which used a multi-stage attack-chain abusing Cloudflare Workers and features of MS Office Word to target users in Central Asia and Eastern Europe
- **doc 4**: pred **ORG** "Cloudflare" [381, 381]
  - _spurious: no gold entity overlaps the predicted ORG span_
  - context: * * Naming conventions of attacker-controlled C2 domains * *: We observed a consistent pattern across all the C2 domains used in this targeted campaign. All the C2 servers used ⟨ORG: Cloudflare⟩ Worker domains and most of the subdomain names were crafted to spoof Microsoft service names such as Office 365. office365.
- **doc 4**: pred **ORG** "MS" [670, 670]
  - _spurious: no gold entity overlaps the predicted ORG span_
  - context: are very unique in this instance so we cannot use them to specifically attribute to any threat actor. # # # * * Document decoy contents * * Each ⟨ORG: MS⟩ Office Word document in this targeted campaign displays an overlay image which will be replaced by text when the document load is completed in the MS Office Word application.
- **doc 4**: pred **ORG** "MS" [696, 696]
  - _spurious: no gold entity overlaps the predicted ORG span_
  - context: contents * * Each MS Office Word document in this targeted campaign displays an overlay image which will be replaced by text when the document load is completed in the ⟨ORG: MS⟩ Office Word application. For the document with MD5 hash: 4cf8b660a79fc1b7cc4ea6422a02347d, seen in Figure 1, the cover image is the logo of the German Federal Foreign Office
- **doc 4**: pred **ORG** "Microsoft" [1715, 1715]
  - _spurious: no gold entity overlaps the predicted ORG span_
  - context: # # # * * Stage - 3: Persistence template * * The template file " Main.dotm " acts as a persistence template since it is loaded whenever the ⟨ORG: Microsoft⟩ Word application is started. Similar to Stage - 2, this is also a macro-based template.

## Targeted confusions (type errors between class pairs)

### RoBERTa-base

**gold GROUP → predicted ORG** (4 examples):

- **doc 4**: gold **GROUP** "CloudAtlas" [605, 605] · pred **ORG** "CloudAtlas" [605, 605]
  - _gold GROUP classified as ORG (exact span)_
  - context: CloudAtlas APT has targeted users in Central Asia and Eastern Europe in the past with documents sent in spear-phishing emails and downloaded remote templates. ⟨ORG: ⟦GROUP: CloudAtlas⟧⟩ has also abused legitimate cloud-based services, such as CloudMe, in the past and used domain names that spoof legitimate Microsoft services. The tactics, techniques, and
- **doc 27**: gold **GROUP** "E.K.P" [2358, 2358] · pred **ORG** "E.K.P" [2358, 2358]
  - _gold GROUP classified as ORG (exact span)_
  - context: " Screenshot of Cassandra Crypter Service Plan & Pricing ") # # # # # Screenshots of the Cassandra Crypter Dashboard and the service ’ s pricing plans While ⟨ORG: ⟦GROUP: E.K.P⟧⟩ expedites the time spent preparing malware variants and malicious documents for the attack campaigns using different tools, they eventually get to the distribution part. Consequently, they will
- **doc 27**: gold **GROUP** "E.K.P" [2399, 2399] · pred **ORG** "E.K.P" [2399, 2399]
  - _gold GROUP classified as ORG (exact span)_
  - context: Consequently, they will check with their manager again for the target details. ⟨ORG: ⟦GROUP: E.K.P⟧⟩ communicates with multiple contacts throughout the day and even uses * Sendspace *   – a free hosting site for instant file transfers – to receive and transfer documents for campaigns. [!
- **doc 32**: gold **GROUP** "GRU" [1247, 1247] · pred **ORG** "GRU" [1247, 1247]
  - _gold GROUP classified as ORG (exact span)_
  - context: least 2007, APT28 primarily targets government, military, and security organizations globally. Researchers have linked APT28 activity to Russia ’ s General Staff Main Intelligence Directorate (⟨ORG: ⟦GROUP: GRU⟧⟩) and 85th Main Special Service Center (GTsSS). In August 2020, we detected an ongoing APT28 campaign, which revealed correlations with a ReconHell / BlackWater

**gold ORG → predicted GROUP** (0 examples):


**gold MALWARE → predicted GROUP** (8 examples):

- **doc 3**: gold **MALWARE** "TokyoX" [0, 0] · pred **GROUP** "TokyoX" [0, 0]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: ⟨GROUP: ⟦MALWARE: TokyoX⟧⟩: DLL side-loading an unknown artifact (Part 2) January 12, 2022 As we mentioned in [the previous post] (https: / / lab52.
- **doc 3**: gold **MALWARE** "TokyoX" [79, 79] · pred **GROUP** "TokyoX" [79, 79]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: lacking further information, we have not been able to identify it as a known threat. Thus, for the moment, we will keep referring to it as ⟨GROUP: ⟦MALWARE: TokyoX⟧⟩. This threat can only be found in memory, since it is encrypted on disk and its loading is performed as described in the previous post.
- **doc 10**: gold **MALWARE** "AtomSilo" [961, 961] · pred **GROUP** "AtomSilo" [961, 961]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: - 2. png) * Figure 4: Original vs Encrypted file * # # # * * Data Leak site * * According to their leak sites, ⟨GROUP: ⟦MALWARE: AtomSilo⟧⟩ actors won't attack the following types of organizations: * Hospitals. * Critical infrastructure facilities (nuclear power plants, power plants, water treatment facilities).
- **doc 10**: gold **MALWARE** "AtomSilo" [1081, 1081] · pred **GROUP** "AtomSilo" [1081, 1081]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: AtomSilo% 20Ransomware / Atom-leak% 20page - 1% 20edited.png) * Figure 5: Data leak site * The first data leak was from a Brazilian Pharmaceutical company. ⟨GROUP: ⟦MALWARE: AtomSilo⟧⟩ published around 900 GB data as shown in the below screenshot:! [] (/ cdn-cgi / image / format = auto / sites / default / files
- **doc 14**: gold **MALWARE** "REvil" [327, 327] · pred **GROUP** "REvil" [327, 327]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: [] (https: / / d39ec1uo9ktrut.cloudfront.net / Figure - 2. png) Recruitment posting for ⟨GROUP: ⟦MALWARE: REvil⟧⟩ from 2020 [Experts often describe] (https: / / www.unodc.org / e4j / en / organized-crime / module - 7 / key-issues / hierarchical-model.html) the hierarchy
- **doc 14**: gold **MALWARE** "Conti" [683, 683] · pred **GROUP** "Conti" [683, 683]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: that, it ’ s only a matter of time before some individuals who believe they aren ’ t getting their fair share become unhappy. Recently, a former ⟨GROUP: ⟦MALWARE: Conti⟧⟩ affiliate was unhappy with their financial portion and decided to disclose the complete Conti attack playbook and their Cobalt Strike infrastructure online, as shown in the screenshot below.
- **doc 14**: gold **MALWARE** "Conti" [697, 697] · pred **GROUP** "Conti" [697, 697]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: believe they aren ’ t getting their fair share become unhappy. Recently, a former Conti affiliate was unhappy with their financial portion and decided to disclose the complete ⟨GROUP: ⟦MALWARE: Conti⟧⟩ attack playbook and their Cobalt Strike infrastructure online, as shown in the screenshot below.!
- **doc 14**: gold **MALWARE** "Conti" [731, 731] · pred **GROUP** "Conti" [731, 731]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: [] (https: / / d39ec1uo9ktrut.cloudfront.net / Figure - 3. png) Disgruntled ⟨GROUP: ⟦MALWARE: Conti⟧⟩ affiliate In the past, ATR has been approached by individuals affiliated with certain RaaS groups expressing grudges with other RaaS members and admins, claiming they haven't been paid

**gold GROUP → predicted MALWARE** (8 examples):

- **doc 4**: gold **GROUP** "CloudFall" [0, 0] · pred **MALWARE** "CloudFall" [0, 0]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: ⟨MALWARE: ⟦GROUP: CloudFall⟧⟩ Targets Researchers and Scientists Invited to International Military Conferences in Central Asia and Eastern Europe September 09, 2021 In August 2021, Zscaler ThreatLabz identified several malicious Microsoft Word
- **doc 4**: gold **GROUP** "CloudFall" [143, 143] · pred **MALWARE** "CloudFall" [143, 143]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: In the remainder of this blog, we'll share the technical details of the attack as well as threat attribution. We have named this threat actor ⟨MALWARE: ⟦GROUP: CloudFall⟧⟩ based on the network infrastructure used by them. There is also a strong overlap between this threat actor and the CloudAtlas APT group.
- **doc 6**: gold **GROUP** "ShinyHunters" [7, 7] · pred **MALWARE** "ShinyHunters" [7, 7]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: Here's how to guard your enterprise against ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩ Aug 23, 2021 There is a group in the cybercriminal underground that is trying to collect troves of enterprise data the same way that millions of gamers collect Pokémon
- **doc 6**: gold **GROUP** "ShinyHunters" [53, 53] · pred **MALWARE** "ShinyHunters" [53, 53]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: to collect troves of enterprise data the same way that millions of gamers collect Pokémon. Since surfacing in April 2020, the group — which refers to itself as ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩ — has been behind some of the most notable data breaches that have been made public. Those include breaches of [Microsoft ’ s GitHub account] (https
- **doc 6**: gold **GROUP** "ShinyHunters" [239, 239] · pred **MALWARE** "ShinyHunters" [239, 239]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: identifiable information that it took from telecom giant AT & T. With figures estimating the average data breach this year is approximately $4.4 million, we can estimate that ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩ has cost companies tens of millions of dollars in damages this year. Primarily operating on Raid Forums, the collective ’ s moniker and motivation can partly be derived
- **doc 6**: gold **GROUP** "ShinyHunters" [313, 313] · pred **MALWARE** "ShinyHunters" [313, 313]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: Umbreon Pokémon] (https: / / twitter.com / sh \ _ corp). As Pokémon players hunt and collect “ shiny ” characters in the game, ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩ collects and resells user data. While the group ’ s targets are spread across different economic sectors, the methods by which they are obtaining organizational data follow a
- **doc 6**: gold **GROUP** "ShinyHunters" [347, 347] · pred **MALWARE** "ShinyHunters" [347, 347]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: While the group ’ s targets are spread across different economic sectors, the methods by which they are obtaining organizational data follow a consistent pattern. ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩ tries to obtain legitimate credentials, most likely for a company's cloud services. From there, the group will seek to target database infrastructure to gather PII to be
- **doc 6**: gold **GROUP** "ShinyHunters" [389, 389] · pred **MALWARE** "ShinyHunters" [389, 389]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: From there, the group will seek to target database infrastructure to gather PII to be resold on marketplaces for profit. Intel 471 has also observed ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩ targeting DevOps personnel or GitHub repository companies in order to steal valid OAuth credentials. These OAuth keys are used to access cloud infrastructure and bypass any two-factor authentication processes

### SecureBERT

**gold GROUP → predicted ORG** (8 examples):

- **doc 27**: gold **GROUP** "E.K.P" [342, 342] · pred **ORG** "E.K.P" [342, 342]
  - _gold GROUP classified as ORG (exact span)_
  - context: [! [Malicious Word document that ⟨ORG: ⟦GROUP: E.K.P⟧⟩. used as attack lure] (data: image / gif; base64, R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw = = " Malicious Word document that E.K.P.
- **doc 27**: gold **GROUP** "E.K.P" [366, 366] · pred **ORG** "E.K.P" [366, 366]
  - _gold GROUP classified as ORG (exact span)_
  - context: [Malicious Word document that E.K.P. used as attack lure] (data: image / gif; base64, R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw = = " Malicious Word document that ⟨ORG: ⟦GROUP: E.K.P⟧⟩. used as attack lure ")!
- **doc 27**: gold **GROUP** "E.K.P" [380, 380] · pred **ORG** "E.K.P" [380, 380]
  - _gold GROUP classified as ORG (exact span)_
  - context: used as attack lure ")! [Malicious Word document that ⟨ORG: ⟦GROUP: E.K.P⟧⟩. used as attack lure] (https: / / quointelligence.eu / wp-content / uploads / 2021 / 06 / image1.
- **doc 27**: gold **GROUP** "E.K.P" [410, 410] · pred **ORG** "E.K.P" [410, 410]
  - _gold GROUP classified as ORG (exact span)_
  - context: used as attack lure] (https: / / quointelligence.eu / wp-content / uploads / 2021 / 06 / image1. jpg " Malicious Word document that ⟨ORG: ⟦GROUP: E.K.P⟧⟩. used as attack lure ")] (https: / / quointelligence.eu / wp-content / uploads / 2021 / 06 / image1.
- **doc 27**: gold **GROUP** "E.K.P" [442, 442] · pred **ORG** "E.K.P" [442, 442]
  - _gold GROUP classified as ORG (exact span)_
  - context: used as attack lure ")] (https: / / quointelligence.eu / wp-content / uploads / 2021 / 06 / image1. jpg " Malicious Word document that ⟨ORG: ⟦GROUP: E.K.P⟧⟩. used as attack lure ") [!
- **doc 27**: gold **GROUP** "E.K.P" [563, 563] · pred **ORG** "E.K.P" [563, 563]
  - _gold GROUP classified as ORG (exact span)_
  - context: 06 / image2 - 300x113. jpg " Description and display of lure document ") # # # # # Word document titled * Azerbaijan-Turkey Military Negotiations.doc * that ⟨ORG: ⟦GROUP: E.K.P⟧⟩. used as lure for their recent attack E.K.P.
- **doc 27**: gold **GROUP** "E.K.P" [847, 847] · pred **ORG** "E.K.P" [847, 847]
  - _gold GROUP classified as ORG (exact span)_
  - context: Its capabilities include keylogging and surveillance through audio and screenshots. Sir Pee and Day to Day Operations at eCrime gang ⟨ORG: ⟦GROUP: E.K.P⟧⟩. - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
- **doc 27**: gold **GROUP** "E.K.P" [930, 930] · pred **ORG** "E.K.P" [930, 930]
  - _gold GROUP classified as ORG (exact span)_
  - context: - - - - Based on what we have learned so far, we dubbed the cybercriminal gang E.K.P, and we understand that they are located in Nigeria. ⟨ORG: ⟦GROUP: E.K.P⟧⟩. starts the day by communicating with customers and its management to determine the needed actions for the day.

**gold ORG → predicted GROUP** (0 examples):


**gold MALWARE → predicted GROUP** (8 examples):

- **doc 14**: gold **MALWARE** "Babuk" [2438, 2438] · pred **GROUP** "Babuk" [2438, 2438]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: The group ’ s comparison to Mossad is extremely doubtful at best, given the drama that has publicly played out. Groove claims several of ⟨GROUP: ⟦MALWARE: Babuk⟧⟩ ’ s victims, including the Metropolitan Police Department, brought them a lot of attention. The several mentions to Babuk isn ’ t by mistake: we have
- **doc 14**: gold **MALWARE** "Babuk" [2460, 2460] · pred **GROUP** "Babuk" [2460, 2460]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: Groove claims several of Babuk ’ s victims, including the Metropolitan Police Department, brought them a lot of attention. The several mentions to ⟨GROUP: ⟦MALWARE: Babuk⟧⟩ isn ’ t by mistake: we have evidence the two groups also have connections, which we ’ ve pieced together from examining the behavior of — and particularly
- **doc 14**: gold **MALWARE** "Babuk" [2621, 2621] · pred **GROUP** "Babuk" [2621, 2621]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: / news / security / babuk-ransomware-is-back-uses-new-version-on-corporate-networks /) the builder for the old versions of its ransomware as it pivoted to a new one for themselves. The attention that ⟨GROUP: ⟦MALWARE: Babuk⟧⟩ drew by hacking and extorting the Metropolitan Police Department meant their brand name became widely known. It also meant that more firms and agencies were interested in finding out
- **doc 14**: gold **MALWARE** "Babuk" [3558, 3558] · pred **GROUP** "Babuk" [3558, 3558]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: / sysinternals / downloads / psexec) to launch the ransomware. # # # Linking Groove to Babuk and BlackMatter As discussed above, there was a fallout within ⟨GROUP: ⟦MALWARE: Babuk⟧⟩. From that fallout, a part of the group stayed together to form Groove.
- **doc 14**: gold **MALWARE** "Babuk" [3578, 3578] · pred **GROUP** "Babuk" [3578, 3578]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: From that fallout, a part of the group stayed together to form Groove. The server that ⟨GROUP: ⟦MALWARE: Babuk⟧⟩ used, which we will refer to as the “ wyyad ” server due to the ending of the onion URL, rebranded in late August 2021. The similarities can be seen in the two screenshots below.
- **doc 14**: gold **MALWARE** "Babuk" [3673, 3673] · pred **GROUP** "Babuk" [3673, 3673]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: / / d39ec1uo9ktrut.cloudfront.net / Figure - 7 \ _ 2. png) The changes to the landing page from Babuk to Groove Aside from this, data from old ⟨GROUP: ⟦MALWARE: Babuk⟧⟩ victims is still hosted on this server. The ATR team found, among others, leaks that belong to: * a major U.S.
- **doc 14**: gold **MALWARE** "Babuk" [3743, 3743] · pred **GROUP** "Babuk" [3743, 3743]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: pharmaceutical company, * a major US police department, * a US based interior shop. All these victims have previously been claimed by (and attributed to) ⟨GROUP: ⟦MALWARE: Babuk⟧⟩. Another gang, known as BlackMatter, uses a variety of locations to host their extorted files, which can be done out of convenience or to avoid a
- **doc 16**: gold **MALWARE** "FiveHands" [525, 525] · pred **GROUP** "FiveHands" [525, 525]
  - _gold MALWARE classified as GROUP (exact span)_
  - context: charge of breaching computer networks received access directly via a Cobalt Strike beacon session. * * * In September 2021 * *, an actor with ties to the ⟨GROUP: ⟦MALWARE: FiveHands⟧⟩ ransomware group claimed access to hundreds of companies, including a U.K. - based logistics company.

**gold GROUP → predicted MALWARE** (8 examples):

- **doc 5**: gold **GROUP** "OilRig" [599, 599] · pred **MALWARE** "OilRig" [599, 599]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: [Iran-linked threat actor group * APT34 *] (https: / / quointelligence.eu / 2020 / 12 / cyber-security-trends-in - 2021 /) (also known as * ⟨MALWARE: ⟦GROUP: OilRig⟧⟩ *) evolving tactics using DNS-over-HTTPS (DoH) as a channel for data exfiltration through an open-source tool. The evolution was first discovered in May 2020, when
- **doc 6**: gold **GROUP** "ShinyHunters" [609, 609] · pred **MALWARE** "ShinyHunters" [609, 609]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: However, tracking actors like this are crucial to preventing your enterprise from being hit with such an attack. The information ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩ gathers is often turned around and sold on the same underground marketplaces where ransomware actors use it to launch their own attacks. If enterprises can move to detect activity
- **doc 6**: gold **GROUP** "ShinyHunters" [641, 641] · pred **MALWARE** "ShinyHunters" [641, 641]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: is often turned around and sold on the same underground marketplaces where ransomware actors use it to launch their own attacks. If enterprises can move to detect activity like ⟨MALWARE: ⟦GROUP: ShinyHunters⟧⟩, they in turn can stop ransomware attacks before they are ever launched. * * APPENDIX: * * * * MITRE ATT & CK Techniques * * *
- **doc 14**: gold **GROUP** "Groove" [3573, 3573] · pred **MALWARE** "Groove" [3573, 3573]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: Linking Groove to Babuk and BlackMatter As discussed above, there was a fallout within Babuk. From that fallout, a part of the group stayed together to form ⟨MALWARE: ⟦GROUP: Groove⟧⟩. The server that Babuk used, which we will refer to as the “ wyyad ” server due to the ending of the onion URL, rebranded in late
- **doc 14**: gold **GROUP** "Groove" [3665, 3665] · pred **MALWARE** "Groove" [3665, 3665]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: [] (https: / / d39ec1uo9ktrut.cloudfront.net / Figure - 7 \ _ 2. png) The changes to the landing page from Babuk to ⟨MALWARE: ⟦GROUP: Groove⟧⟩ Aside from this, data from old Babuk victims is still hosted on this server. The ATR team found, among others, leaks that belong to: *
- **doc 14**: gold **GROUP** "Groove" [3979, 3979] · pred **MALWARE** "Groove" [3979, 3979]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: [] (https: / / d39ec1uo9ktrut.cloudfront.net / Figure - 9. png) Another ⟨MALWARE: ⟦GROUP: Groove⟧⟩ victim but stored on their own page The affected company does not meet BlackMatter ’ s “ requirements, ” the group has said it only goes after companies that
- **doc 14**: gold **GROUP** "Groove" [4547, 4547] · pred **MALWARE** "Groove" [4547, 4547]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: he who controls the victim's networks. # # # MITRE TTPs We have compiled a list of TTPs based on older Babuk cases and some recent cases linked to ⟨MALWARE: ⟦GROUP: Groove⟧⟩: * T1190: Exploit Public-Facing Application (VPN services) * T1003: OS Credential Dumping * T1078.002: Valid Accounts: Domain Accounts * T1059: Command and
- **doc 26**: gold **GROUP** "DarkSide" [258, 258] · pred **MALWARE** "DarkSide" [258, 258]
  - _gold GROUP classified as MALWARE (exact span)_
  - context: : / / lh5. googleusercontent.com / 8H7kJzvdlCu6g5EeWxRyvr0kw2eL1n9PG7X24yHUu1zciDmVVokUP41oAaRoPGr1pKj6IK \ _ dbPRTymb5r8HTEUIxQ5rNkmj \ _ y4nyia1OemRIYq421ncZP4yoRYaB \ _ 2tCjTS8ALjb = s0) The most attack of the measured time period was the ⟨MALWARE: ⟦GROUP: DarkSide⟧⟩ ransomware attack against Colonial Pipeline in May 2021. That attack drew heavy attention to the impact these services could have on government organizations and supply chains.

## Origin of spurious predictions

A prediction with no gold match in this schema can still land on a real entity of the original dataset, annotated with a class that the project excludes (TOOL, SECTOR, TIMEX...). Telling these apart from the 'true' spurious predictions is informative: they are entities that the model recognizes and the schema discards, rather than hallucinations.

**RoBERTa-base**: spurious predictions by original annotation: TOOL=4, CON=11, TACTIC=25, TECHNIQUE=5, SECTOR=20, CodeSnippet=0, DATE=0, truly_spurious=157

Spurious predictions that hit a real TOOL (4):

- **doc 21**: pred **MALWARE** "Necrobrowser" [1091, 1091]
  - _predicted MALWARE, TOOL in the original annotation (class remapped to O)_
  - context: Modliska graphical user interface (GUI). * Muraena / ⟨MALWARE: Necrobrowser⟩: Muraena / Necrobrowser is a two-part tool for phishing session cookies, credentials, and much more. Created in 2019 by Giuseppe Trotta and Michele Orrù, Muraena
- **doc 21**: pred **MALWARE** "Necrobrowser" [1095, 1095]
  - _predicted MALWARE, TOOL in the original annotation (class remapped to O)_
  - context: Modliska graphical user interface (GUI). * Muraena / Necrobrowser: Muraena / ⟨MALWARE: Necrobrowser⟩ is a two-part tool for phishing session cookies, credentials, and much more. Created in 2019 by Giuseppe Trotta and Michele Orrù, Muraena runs server-side and uses
- **doc 21**: pred **MALWARE** "Necrobrowser" [1167, 1167]
  - _predicted MALWARE, TOOL in the original annotation (class remapped to O)_
  - context: properly rewrite all the traffic needed to not alert the victim. Once the victim's credentials and session cookie has been harvested by the threat actor, they can deploy ⟨MALWARE: Necrobrowser⟩. Necrobrowser is a headless browser, which is a browser without a graphical user interface used for automation, that leverages the stolen session cookies to log into the
- **doc 21**: pred **MALWARE** "Necrobrowser" [1169, 1169]
  - _predicted MALWARE, TOOL in the original annotation (class remapped to O)_
  - context: Once the victim's credentials and session cookie has been harvested by the threat actor, they can deploy Necrobrowser. ⟨MALWARE: Necrobrowser⟩ is a headless browser, which is a browser without a graphical user interface used for automation, that leverages the stolen session cookies to log into the target site

**SecureBERT**: spurious predictions by original annotation: TOOL=12, CON=11, TACTIC=20, TECHNIQUE=2, SECTOR=28, CodeSnippet=0, DATE=0, truly_spurious=135

Spurious predictions that hit a real TOOL (8):

- **doc 20**: pred **MALWARE** "MultiloginBot" [1, 1]
  - _predicted MALWARE, TOOL in the original annotation (class remapped to O)_
  - context: New ⟨MALWARE: MultiloginBot⟩ Phishing Campaign October 22, 2021 Multilogin is an application designed to make it easier to log into multiple accounts on a single website or platform simultaneously. Recently, Zscaler ThreatLabz has come across a live phishing campaign that is targeting genuine Multilogin users by tricking the users into downloading a malicious installer.
- **doc 20**: pred **MALWARE** "multilogin" [147, 147]
  - _predicted MALWARE, TOOL in the original annotation (class remapped to O)_
  - context: website layout to the url pattern used for downloading the application, in order to impersonate as the legitimate website. The malicious installer installs a stealer (named as ⟨MALWARE: multilogin⟩), written in Dotnet, on the compromised machine. This stealer gathers sensitive information from the victim's system and sends it to its telegrambot in a zip format
- **doc 21**: pred **MALWARE** "Necrobrowser" [1095, 1095]
  - _predicted MALWARE, TOOL in the original annotation (class remapped to O)_
  - context: Modliska graphical user interface (GUI). * Muraena / Necrobrowser: Muraena / ⟨MALWARE: Necrobrowser⟩ is a two-part tool for phishing session cookies, credentials, and much more. Created in 2019 by Giuseppe Trotta and Michele Orrù, Muraena runs server-side and uses
- **doc 21**: pred **MALWARE** "Necrobrowser" [1167, 1167]
  - _predicted MALWARE, TOOL in the original annotation (class remapped to O)_
  - context: properly rewrite all the traffic needed to not alert the victim. Once the victim's credentials and session cookie has been harvested by the threat actor, they can deploy ⟨MALWARE: Necrobrowser⟩. Necrobrowser is a headless browser, which is a browser without a graphical user interface used for automation, that leverages the stolen session cookies to log into the
- **doc 21**: pred **MALWARE** "Evilginx2" [1229, 1229]
  - _predicted MALWARE, TOOL in the original annotation (class remapped to O)_
  - context: site and do things such as change passwords, disable Google Workspace notifications, dump emails, change SSH session keys in GitHub, and download all code repositories. ⟨MALWARE: Evilginx2⟩: Evilginx2 is an easy to use, transparent reverse proxy written in Golang by security researcher and developer Kuba Gretzky (Figure 6). This is a popular
- **doc 27**: pred **MALWARE** "Cassandra" [2008, 2008]
  - _predicted MALWARE, TOOL in the original annotation (class remapped to O)_
  - context: obfuscation of the payloads, the threat actor used the online service known as   Cassandra Crypter. # # # Cassandra Crypter Service: Based on their website, ⟨MALWARE: Cassandra⟩ Crypter Service describes itself as: > > * A cloud crypter which is coded by the coder of PoisonCrypter, it will be updated daily twice or even thrice
- **doc 27**: pred **MALWARE** "Cassandra" [2173, 2173]
  - _predicted MALWARE, TOOL in the original annotation (class remapped to O)_
  - context: Screenshot of Cassandra Crypter Service] (data: image / gif; base64, R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw = = " Screenshot of Cassandra Crypter Service ")! [Screenshot of ⟨MALWARE: Cassandra⟩ Crypter Service] (https: / / quointelligence.eu / wp-content / uploads / 2021 / 06 / image7 - 1024x815. jpg " Screenshot of Cassandra Crypter Service "
- **doc 27**: pred **MALWARE** "Cassandra" [2273, 2273]
  - _predicted MALWARE, TOOL in the original annotation (class remapped to O)_
  - context: & Pricing] (data: image / gif; base64, R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw = = " Screenshot of Cassandra Crypter Service Plan & Pricing ")! [Screenshot of ⟨MALWARE: Cassandra⟩ Crypter Service Plan & Pricing] (https: / / quointelligence.eu / wp-content / uploads / 2021 / 06 / image8. jpg " Screenshot of Cassandra Crypter Service

## Divergent cases between RoBERTa and SecureBERT

### SecureBERT right, RoBERTa wrong (8 examples)

- **doc 2**: gold **MALWARE** "KPOT" [580, 580]
  - RoBERTa: missed (no prediction overlaps the gold entity)
  - SecureBERT: correct → MALWARE "KPOT" [580, 580]
  - context: anti-malware products. In October 2020, a known account on a well-known cybercrime forum linked to the REvil ransomware gang placed a bid for the source code to the ⟦MALWARE: KPOT⟧ info stealer. While Intel 471 cannot definitively say that the code was awarded to the account, it was the only bid placed and the auction was closed shortly
- **doc 3**: gold **MALWARE** "TokyoX" [0, 0]
  - RoBERTa: type → GROUP "TokyoX" [0, 0]
  - SecureBERT: correct → MALWARE "TokyoX" [0, 0]
  - context: ⟦MALWARE: TokyoX⟧: DLL side-loading an unknown artifact (Part 2) January 12, 2022 As we mentioned in [the previous post] (https: / / lab52.
- **doc 3**: gold **MALWARE** "TokyoX" [79, 79]
  - RoBERTa: type → GROUP "TokyoX" [79, 79]
  - SecureBERT: correct → MALWARE "TokyoX" [79, 79]
  - context: lacking further information, we have not been able to identify it as a known threat. Thus, for the moment, we will keep referring to it as ⟦MALWARE: TokyoX⟧. This threat can only be found in memory, since it is encrypted on disk and its loading is performed as described in the previous post.
- **doc 3**: gold **MALWARE** "PlugX" [1378, 1378]
  - RoBERTa: missed (no prediction overlaps the gold entity)
  - SecureBERT: correct → MALWARE "PlugX" [1378, 1378]
  - context: fact of removing the MZ characters from the beginning of the binary and replacing them with another string. This last characteristic is very common in APT groups that use ⟦MALWARE: PlugX⟧ as the main threat, where instead of using “ tokyo ” to replace MZ, they usually add “ plug ” at the beginning, which has motivated the
- **doc 3**: gold **MALWARE** "PlugX" [1425, 1425]
  - RoBERTa: missed (no prediction overlaps the gold entity)
  - SecureBERT: correct → MALWARE "PlugX" [1425, 1425]
  - context: they usually add “ plug ” at the beginning, which has motivated the name of the threat. All of this explains [the attribution of this hash to ⟦MALWARE: PlugX⟧] (https: / / www.virustotal.com / gui / file / 382b3d3bb1be4f14dbc1e82a34946a52795288867ed86c6c43e4f981729be4fc / detection) by some antivirus engines, although as it has been observed in the post
- **doc 3**: gold **ORG** "Lab52" [1568, 1568]
  - RoBERTa: boundary → ORG "Lab52 ’" [1568, 1569]
  - SecureBERT: correct → ORG "Lab52" [1568, 1568]
  - context: | 382b3d3bb1be4f14dbc1e82a34946a52795288867ed86c6c43e4f981729be4fc | Dll | | 3493331e8f6151a37a48d11243e0fa32e756e8ca78a454912630865b48a43693 | TokyoX ciphered | | 6370aa86e4bd2079913553bf34a5fe983b54d4907d168b278d6fe3caaf278d13 | Zip File | | 31.192.107 [.] 187: 443 | C2 | Customers with ⟦ORG: Lab52⟧ ’ s APT intelligence private feed service already have more tools and means of detection for this campaign. In case of having threat hunting service or being client of
- **doc 3**: gold **ORG** "Lab52" [1615, 1615]
  - RoBERTa: boundary → ORG "Lab52 ’" [1615, 1616]
  - SecureBERT: correct → ORG "Lab52" [1615, 1615]
  - context: In case of having threat hunting service or being client of S2Grupo CERT, this intelligence has already been applied. If you need more information about ⟦ORG: Lab52⟧ ’ s private APT intelligence feed service, you can contact us through the [following link] (https: / / lab52. io / contact)
- **doc 4**: gold **GROUP** "CloudFall" [0, 0]
  - RoBERTa: type → MALWARE "CloudFall" [0, 0]
  - SecureBERT: correct → GROUP "CloudFall" [0, 0]
  - context: ⟦GROUP: CloudFall⟧ Targets Researchers and Scientists Invited to International Military Conferences in Central Asia and Eastern Europe September 09, 2021 In August 2021, Zscaler ThreatLabz identified several malicious Microsoft Word

### RoBERTa right, SecureBERT wrong (8 examples)

- **doc 1**: gold **ORG** "MS" [1054, 1054]
  - RoBERTa: correct → ORG "MS" [1054, 1054]
  - SecureBERT: missed (no prediction overlaps the gold entity)
  - context: Net and without obfuscation whose only purpose is to drop in the system a. vbs file that disables a large number of system security policies, including those of Windows Defender and ⟦ORG: MS⟧ Office. *!
- **doc 2**: gold **MALWARE** "Cobalt Strike" [318, 319]
  - RoBERTa: correct → MALWARE "Cobalt Strike" [318, 319]
  - SecureBERT: boundary → MALWARE "Cobalt" [318, 318]
  - context: Intercept data entered into forms in the browser and send them to a malware control server (data exfiltration) * Install other software for malicious use, such as ⟦MALWARE: Cobalt Strike⟧ (for lateral movement) * Perform distributed denial of service (DDoS) attacks against different resources, such as a domain or IP address (website downtime)
- **doc 3**: gold **MALWARE** "HttpBrowser" [1487, 1487]
  - RoBERTa: correct → MALWARE "HttpBrowser" [1487, 1487]
  - SecureBERT: missed (no prediction overlaps the gold entity)
  - context: it is a somewhat smaller threat, which is not developed in Delphi as plugx and that keeps a greater resemblance to HttpBrowser in terms of capabilities. However, ⟦MALWARE: HttpBrowser⟧ does not share code or style of command codes with this sample, so it is most likely a different tool for the first infection stage. | aftdoslma |
- **doc 3**: gold **MALWARE** "TokyoX" [1546, 1546]
  - RoBERTa: correct → MALWARE "TokyoX" [1546, 1546]
  - SecureBERT: missed (no prediction overlaps the gold entity)
  - context: aftdoslma | Mutex | | C: \ Users \ Public \ Z46F4501 - F44G - 4DLS-AV8E - 4E4DFDY918FG-DL5F102TVSFG7 | Path | | 382b3d3bb1be4f14dbc1e82a34946a52795288867ed86c6c43e4f981729be4fc | Dll | | 3493331e8f6151a37a48d11243e0fa32e756e8ca78a454912630865b48a43693 | ⟦MALWARE: TokyoX⟧ ciphered | | 6370aa86e4bd2079913553bf34a5fe983b54d4907d168b278d6fe3caaf278d13 | Zip File | | 31.192.107 [.] 187: 443 | C2 | Customers with Lab52 ’ s APT intelligence private feed service already
- **doc 3**: gold **ORG** "S2Grupo" [1599, 1599]
  - RoBERTa: correct → ORG "S2Grupo" [1599, 1599]
  - SecureBERT: missed (no prediction overlaps the gold entity)
  - context: ’ s APT intelligence private feed service already have more tools and means of detection for this campaign. In case of having threat hunting service or being client of ⟦ORG: S2Grupo⟧ CERT, this intelligence has already been applied. If you need more information about Lab52 ’ s private APT intelligence feed service, you can contact us through the
- **doc 4**: gold **LOC** "Central Asia" [11, 12]
  - RoBERTa: correct → LOC "Central Asia" [11, 12]
  - SecureBERT: boundary → LOC "Central" [11, 11]
  - context: CloudFall Targets Researchers and Scientists Invited to International Military Conferences in ⟦LOC: Central Asia⟧ and Eastern Europe September 09, 2021 In August 2021, Zscaler ThreatLabz identified several malicious Microsoft Word documents which used a multi-stage attack-chain abusing Cloudflare Workers and features of
- **doc 4**: gold **LOC** "Eastern Europe" [14, 15]
  - RoBERTa: correct → LOC "Eastern Europe" [14, 15]
  - SecureBERT: boundary → LOC "Eastern" [14, 14]
  - context: CloudFall Targets Researchers and Scientists Invited to International Military Conferences in Central Asia and ⟦LOC: Eastern Europe⟧ September 09, 2021 In August 2021, Zscaler ThreatLabz identified several malicious Microsoft Word documents which used a multi-stage attack-chain abusing Cloudflare Workers and features of MS Office Word
- **doc 4**: gold **LOC** "Central Asia" [50, 51]
  - RoBERTa: correct → LOC "Central Asia" [50, 51]
  - SecureBERT: boundary → LOC "Central" [50, 50]
  - context: In August 2021, Zscaler ThreatLabz identified several malicious Microsoft Word documents which used a multi-stage attack-chain abusing Cloudflare Workers and features of MS Office Word to target users in ⟦LOC: Central Asia⟧ and Eastern Europe. Based on the social engineering lures used in the decoy content, we conclude with a moderate confidence level that the targets of this campaign were

### Both wrong, in different ways (8 examples)

- **doc 4**: gold **LOC** "Eastern Europe" [53, 54]
  - RoBERTa: missed (no prediction overlaps the gold entity)
  - SecureBERT: boundary → LOC "Eastern" [53, 53]
  - context: , Zscaler ThreatLabz identified several malicious Microsoft Word documents which used a multi-stage attack-chain abusing Cloudflare Workers and features of MS Office Word to target users in Central Asia and ⟦LOC: Eastern Europe⟧. Based on the social engineering lures used in the decoy content, we conclude with a moderate confidence level that the targets of this campaign were scientists and researchers
- **doc 4**: gold **GROUP** "CloudFall" [143, 143]
  - RoBERTa: type → MALWARE "CloudFall" [143, 143]
  - SecureBERT: missed (no prediction overlaps the gold entity)
  - context: In the remainder of this blog, we'll share the technical details of the attack as well as threat attribution. We have named this threat actor ⟦GROUP: CloudFall⟧ based on the network infrastructure used by them. There is also a strong overlap between this threat actor and the CloudAtlas APT group.
- **doc 4**: gold **GROUP** "CloudAtlas APT" [165, 166]
  - RoBERTa: boundary → ORG "CloudAtlas" [165, 165]
  - SecureBERT: boundary → GROUP "CloudAtlas" [165, 165]
  - context: We have named this threat actor CloudFall based on the network infrastructure used by them. There is also a strong overlap between this threat actor and the ⟦GROUP: CloudAtlas APT⟧ group. We will explain this in more detail in the threat attribution section of the blog.
- **doc 4**: gold **GROUP** "CloudAtlas APT" [575, 576]
  - RoBERTa: boundary → ORG "CloudAtlas" [575, 575]
  - SecureBERT: boundary → GROUP "CloudAtlas" [575, 575]
  - context: in the eastern part of the world. By combining all of the above observations, we can say with a moderate confidence level that there is an overlap with ⟦GROUP: CloudAtlas APT⟧ threat actor. CloudAtlas APT has targeted users in Central Asia and Eastern Europe in the past with documents sent in spear-phishing emails and downloaded remote templates.
- **doc 4**: gold **GROUP** "CloudAtlas APT" [580, 581]
  - RoBERTa: boundary → ORG "CloudAtlas" [580, 580]
  - SecureBERT: boundary → GROUP "CloudAtlas" [580, 580]
  - context: By combining all of the above observations, we can say with a moderate confidence level that there is an overlap with CloudAtlas APT threat actor. ⟦GROUP: CloudAtlas APT⟧ has targeted users in Central Asia and Eastern Europe in the past with documents sent in spear-phishing emails and downloaded remote templates. CloudAtlas has also abused legitimate cloud-based services
- **doc 4**: gold **ORG** "German Federal Foreign Office." [723, 727]
  - RoBERTa: boundary → ORG "German Federal Foreign Office" [723, 726]
  - SecureBERT: boundary → LOC "German" [723, 723]
  - context: completed in the MS Office Word application. For the document with MD5 hash: 4cf8b660a79fc1b7cc4ea6422a02347d, seen in Figure 1, the cover image is the logo of the ⟦ORG: German Federal Foreign Office .⟧!
- **doc 6**: gold **ORG** "Amazon Web Services" [1046, 1048]
  - RoBERTa: missed (no prediction overlaps the gold entity)
  - SecureBERT: boundary → ORG "Amazon" [1046, 1046]
  - context: https: / / attack.mitre.org / techniques / T1580)] - Reset passwords for accounts with access to the victim organization ’ s GitHub software repository system and sought ⟦ORG: Amazon Web Services⟧ (AWS) keys. * * Lateral Movement * * [[TA0008] (https: / / attack.mitre.org / tactics / TA0008)] * Exploitation of
- **doc 8**: gold **MALWARE** "Cobalt Strike beacon" [2719, 2721]
  - RoBERTa: boundary → MALWARE "Cobalt Strike" [2719, 2720]
  - SecureBERT: boundary → MALWARE "Cobalt" [2719, 2719]
  - context: with the MD5 hash 116301FD453397FDF3CB291341924147. This file is packed and decrypted in memory to produce a Cobalt Strike stager with the MD5 hash 38DB72B33ABCEA250F5B7CB5AB514B2C, which further downloads the ⟦MALWARE: Cobalt Strike beacon⟧. Figure 11 below shows interesting strings in the Cobalt Strike stager that impersonates a [jQuery request] (https: / / github.com / threatexpress / malleable-c2 /

## Effect of casing

**RoBERTa-base**: recall by casing (recognized with exact bounds and type):

| Scope | lower (recall) | cased (recall) |
|---|---|---|
| all | 88.89% (96/108) | 74.79% (813/1087) |
| MALWARE | 0.0% (0/6) | 80.96% (336/415) |
| GROUP | n/a (0/0) | 40.85% (87/213) |

**SecureBERT**: recall by casing (recognized with exact bounds and type):

| Scope | lower (recall) | cased (recall) |
|---|---|---|
| all | 90.74% (98/108) | 74.7% (812/1087) |
| MALWARE | 16.67% (1/6) | 76.87% (319/415) |
| GROUP | n/a (0/0) | 52.11% (111/213) |

## Outcome of gold entities by number of words

**RoBERTa-base**: outcome of gold entities by number of words:

| Bucket | correct | type | boundary | missed | total |
|---|---|---|---|---|---|
| one word | 79.65% | 6.33% | 1.85% | 12.17% | 1027 |
| multiple words | 54.17% | 1.19% | 36.9% | 7.74% | 168 |

**SecureBERT**: outcome of gold entities by number of words:

| Bucket | correct | type | boundary | missed | total |
|---|---|---|---|---|---|
| one word | 85.2% | 5.36% | 0.1% | 9.35% | 1027 |
| multiple words | 20.83% | 0.0% | 72.62% | 6.55% | 168 |

## Boundary errors due only to punctuation

Boundary errors that differ from the overlapping gold only by a punctuation token at the edges: these are trivial errors, partly annotation noise (the gold absorbs a final period or a table separator and the model predicts the clean span). The total equals the official boundary count; the table separates this trivial share from the other boundary errors (errors on multi-word entities).

| Model | total boundary | punctuation only | of which the punctuation is in the gold |
|---|---|---|---|
| RoBERTa-base | 78 | 14 (17.95%) | 4 |
| SecureBERT | 194 | 7 (3.61%) | 7 |

## Cyber-specific vs context classes

Mean per-class F1 over the seeds, recomputed from the raw predictions, compared with the expectation from the literature (RoBERTa-base row, cyber-only setup).

| Class | RoBERTa-base | SecureBERT | Literature reference |
|---|---|---|---|
| MALWARE | 72.92 ± 0.3 | 67.51 ± 1.78 | 69 |
| GROUP | 46.11 ± 2.79 | 54.56 ± 3.19 | 49 |
| ORG | 82.92 ± 1.85 | 75.92 ± 5.53 | 86 |
| LOC | 84.83 ± 1.27 | 68.39 ± 1.2 | 84 |

---

To regenerate this document: `python -m src.evaluation.error_analysis`
