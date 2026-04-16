from transformers import pipeline

txt1 = """Auflösung Vereinbarung Pflege Naturschutzgebiet Niederriet Bilten 
Sehr geehrter Hen Gemeindepräsident
Wir danken lhnen für den Brief vom 26. Februar 2014, worin Sie den Wunsch äussern, die
Vereinbarung vom 1. Februar 1994 zur Pflege des Naturschutzgebietes Niederriet aufzulösen.
Wir sind aufgrund lhrer Begründung mit der Auflösung dieser Vereinbarung ausserhalb
der vereinbarten Kündigungsmodalitäten einverstanden und möchten unsererseits diese
Auflösung bestätigen.
Wir danken dem Forstbetrieb der Gemeinde Glarus Nord und ihren Vorgängern vom Forstbetrieb
Bilten für die stets gute Zusammenarbeit und die gute Ausführung der vereinbarten
Arbeiten."""

txt1 = txt1.replace('\n', ' ')
txt1_splits = txt1.split('.')

txt2 = """
Gedanken, Erkenntnisse nach einem Jahr als Gebietsbetreuer im
Schutzgebiet Bilten
Abfälle: Möglich auch über
die ARA und Werkhöfe. In den Gräben können die Abfälle im Winter am besten gesammelt
werden, nicht durch Pflanzen verdeckt.
Kontakt mit Bewirtschaftern: Es gab keine Probleme. Sie waren interessiert was ich mache.
Das Gebiet 12 ist nur teilweise gemäht und im Gebiet steht schon länger ein
landwirtschaftliches Gerät und eine alte Blache. Dieser Bewirtschafter zeigte kein grosses
Interesse an der Fläche.
Alte Schöpfe: Einige sind am Verfallen und es liegen teils Gerätschaften herum.
Armenische Brombeeren: In den Gebieten 1 und 3 wachsen diese. Ernst und ich haben sie
zurückgeschnitten und teilweise die Wurzeln ausgegraben und auf Haufen deponiert. Der
Erfolg ist rel. gut, auch wenn im 2021 wieder einige ausgetrieben haben.
Sommerflieder: Nur im Gebiet 1 habe ich einen Strauch gefunden und komplett entfernt.
Trotzdem können sie überall wieder aufkommen.
Einjähriges Berufkraut: In den Gebieten 1 und 7 wachsen sie, noch in rel. kleiner Anzahl. Bei
den Begehungen möglichst alle mit Wurzeln entfernen, Berufkräuter sind extrem invasiv.
Goldruten: 2, 3 Personen allein könne diese nicht in ein paar Jahren ausrotten. Die
Bekämpfung von Goldruten sei eine Lebensaufgabe {Aussage eines Gärtners). Wenn die
Bewirtschafter die Flächen Anfangs September mähen und das Gut dann mitnehmen, sind
die Samen wahrscheinlich grösstenteils noch nicht ausgereift. Bin ich da falsch? Das
Schnittgut darf ja später nicht auf „unsere" Flächen ausgebracht werden. Beim Ausreissen
kam ich vielfach nur den Stängel aus dem Boden, die Seitentriebe blieben drin. In der
Winterzeit komme ich besser an die Wurzeln heran und kann sie ausgraben. Zudem sind die
andern Pflanzen klein, deshalb das Gebiet übersichtlicher, aber die G.R. nicht gleich gut zu
erkennen. Reinbestände haben ein dichtes Wurzelgeflecht. Mit dem abgesägten Eispickel
geht es einigermassen. Meine Idee: im Winter mit einem Traktor und einem Roderechen
einen Versuchsstreifen ca. 15 cm tief aufreissen lassen. Der Betreuer und Helfer müssten
dort möglichst alle Goldrutenwurzeln ausjäten, dann mit gewünschten Pflanzen ansähen.
Der betroffene Bewirtschafter müsste wahrscheinlich auch ja sagen.
Goldruten in einzelnen Gebieten ausrotten: in den Gebieten 1, 2 und 4 möglich und bei 1
und 2 sollte es kein Problem sein. Im Gebiet 9 und ev. im 11 sind einige kleinere
Reinbestände: kann man diese mit GPS lokalisieren und gezielt 2- 3 Mal von Hand mähen?
Hinweistafeln: Diese sind teilweise in einem sehr schlechten Zustand.
Vernässen: Im Gebiet 8 könnten 2 wenig tiefe Gräben gegen den Äschenbach mit kleinem
Aufwand „verstopft" werden
"""

labels_type = ["Bericht", "Brief"]
labels_content = ["Naturschutzgebiet", "Wald", "Artenschutz", "ARA", "Fauna", "Flora"]

pipe = pipeline(model="Sahajtomar/German_Zeroshot")

results = []

for i, split in enumerate(txt1_splits):
    try:
        result = pipe(
            split,
            candidate_labels=labels_content,
        )
        results.append(
            {"sequence": result["sequence"], "score": result["scores"]}
        )
    except:
        print("couldn't classify split with index", i)

print("labels: ", labels_content)
print(results)