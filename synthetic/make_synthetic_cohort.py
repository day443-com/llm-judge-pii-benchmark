#!/usr/bin/env python3
"""Deterministic generator of a fully synthetic mini-cohort of 200 de-identified Ukrainian clinical records.

Everything is invented from templates (seed 443, standard library only). No real data was used or read.
Personal data appears only as typed placeholders [ПАЦІЄНТ_1] [ОСОБА_1] [РОДИЧ_1] [НОМЕР_1] [АДРЕСА_1]
[ТЕЛЕФОН_1] [EMAIL_1]. Open by policy: dates of birth, staff names (invented surnames), the fictional clinic,
internal record numbers.

Usage: python make_synthetic_cohort.py OUT.jsonl.gz
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import random
import re
import sys
from collections import Counter

SEED = 443
N_DOCS = 200
N_PAT = 30

CLINIC = "Медичний центр «Приклад»"
CLINIC_ADDR = "м. Вербоград, вул. Тиха Левада, 1"
CLINIC_TEL = "+380 00 000 00 12"

# invented surnames: syllable combinations (checked against a blocklist of very common surnames)
_S1 = ["Вар", "Ліс", "Гор", "Зір", "Квіт", "Бур", "Лад", "Мир", "Сив", "Тов", "Хвил", "Грон", "Пел", "Дзвін",
       "Крин", "Ясен", "Верб", "Луж", "Стеж", "Оле"]
_S2 = ["е", "ян", "ієв", "ов", "ин", "а", "ів", "ач"]
_S3 = ["чук", "ко", "ець", "ай", "ик", "ун"]
COMMON50 = {"Шевченко", "Коваленко", "Бондаренко", "Ткаченко", "Кравченко", "Коваль", "Олійник", "Шевчук", "Поліщук",
            "Бойко", "Ткачук", "Мороз", "Марченко", "Кравчук", "Мельник", "Петренко", "Лисенко", "Мельничук",
            "Кузьменко", "Савчук", "Руденко", "Гончаренко", "Бондар", "Клименко", "Павленко", "Савченко", "Іванов",
            "Харченко", "Мазур", "Мартинюк", "Гриценко", "Яковенко", "Попович", "Левченко", "Романюк", "Федоренко",
            "Гаврилюк", "Тимошенко", "Литвиненко", "Дмитренко", "Приходько", "Сидоренко", "Петрук", "Гуменюк",
            "Козак", "Захарченко", "Остапчук", "Павлюк", "Ковальчук", "Іваненко", "Мироненко"}
SPEC = ["кардіолог", "терапевт", "ендокринолог", "невролог", "гастроентеролог", "пульмонолог", "ортопед-травматолог",
        "хірург", "отоларинголог", "офтальмолог", "дерматолог", "сімейний лікар", "уролог", "гінеколог"]
INIT = "АБВГДЕЄІКЛМНОПРСТЮЯ"


def surname(rng):
    while True:
        s = rng.choice(_S1) + rng.choice(_S2) + rng.choice(_S3)
        if s not in COMMON50:
            return s


def doc_name(rng):
    return f"{surname(rng)} {rng.choice(INIT)}.{rng.choice(INIT)}."


# ---------------------------------------------------------------- medical knowledge (generic)
COND = {
    "ГХ": dict(dx="Есенціальна (первинна) гіпертензія", code="I10",
               compl=["головний біль у потиличній ділянці", "запаморочення", "епізоди підвищення артеріального тиску до 160/100 мм рт. ст.", "відчуття важкості в голові вранці", "швидка втомлюваність"],
               hist="Артеріальна гіпертензія відома близько {n} років, нерегулярно контролює тиск вдома.",
               meds=[("Периндоприл", "5 мг", "1 таблетка вранці"), ("Амлодипін", "5 мг", "1 таблетка ввечері"), ("Індапамід", "1,5 мг", "1 таблетка вранці")],
               recs=["контроль артеріального тиску двічі на добу з веденням щоденника", "обмеження кухонної солі до 5 г на добу", "повторний огляд через 4 тижні"], bp=True),
    "ЦД": dict(dx="Цукровий діабет 2 типу без ускладнень", code="E11.9",
               compl=["спрагу", "сухість у роті", "підвищену втомлюваність", "поліурію", "поодинокі коливання глікемії до 11 ммоль/л"],
               hist="Цукровий діабет 2 типу діагностовано {n} років тому, приймає цукрознижувальну терапію.",
               meds=[("Метформін", "1000 мг", "1 таблетка двічі на добу після їжі"), ("Гліклазид МR", "60 мг", "1 таблетка вранці"), ("Розувастатин", "10 мг", "1 таблетка ввечері")],
               recs=["самоконтроль глікемії натще та через 2 години після їжі", "дієта з обмеженням легкозасвоюваних вуглеводів", "огляд офтальмолога та ендокринолога раз на рік"], bp=False),
    "ІХС": dict(dx="Стабільна стенокардія напруження, II ФК", code="I25.1",
                compl=["стискаючий біль за грудниною при швидкій ходьбі", "задишку при підйомі на 2 поверх", "серцебиття", "відчуття перебоїв у роботі серця"],
                hist="Ішемічна хвороба серця понад {n} років, стентування не проводилось.",
                meds=[("Бісопролол", "5 мг", "1 таблетка вранці"), ("Ацетилсаліцилова кислота", "75 мг", "1 таблетка після вечері"), ("Аторвастатин", "20 мг", "1 таблетка ввечері")],
                recs=["уникати значних фізичних навантажень", "нітрогліцерин сублінгвально при больовому нападі", "контрольна ЕКГ через 1 місяць"], bp=True),
    "ГРВІ": dict(dx="Гостра інфекція верхніх дихальних шляхів неуточнена", code="J06.9",
                 compl=["закладеність носа", "першіння та біль у горлі", "кашель сухий", "підвищення температури до 37,8 °C", "загальну слабкість"],
                 hist="Захворів(ла) гостро {n} дні тому, після переохолодження.",
                 meds=[("Парацетамол", "500 мг", "1 таблетка при температурі вище 38,5 °C, не частіше 4 разів на добу"), ("Ксилометазолін", "0,1%", "по 1-2 краплі в ніс до 3 разів на добу не більше 5 днів"), ("Амброксол", "30 мг", "1 таблетка тричі на добу")],
                 recs=["рясне тепле пиття", "ліжковий режим 3-5 днів", "повторне звернення при погіршенні стану або температурі понад 3 доби"], bp=False),
    "ГАСТ": dict(dx="Хронічний гастрит неуточнений", code="K29.5",
                 compl=["тупий біль в епігастрії після їжі", "печію", "відчуття переповнення шлунка", "нудоту зранку"],
                 hist="Скарги турбують періодично близько {n} років, загострення пов'язує з порушенням дієти.",
                 meds=[("Омепразол", "20 мг", "1 капсула за 30 хвилин до сніданку"), ("Ребаміпід", "100 мг", "1 таблетка тричі на добу"), ("Алюмінію фосфат", "20 г", "1 пакетик при печії")],
                 recs=["дробове харчування 5-6 разів на добу", "виключити гостру, смажену їжу, алкоголь", "тест на Helicobacter pylori"], bp=False),
    "ГЕРХ": dict(dx="Гастроезофагеальна рефлюксна хвороба без езофагіту", code="K21.9",
                 compl=["печію після їжі та вночі", "відрижку кислим", "відчуття грудки в горлі"],
                 hist="Печія турбує протягом {n} років, посилюється в положенні лежачи.",
                 meds=[("Езомепразол", "20 мг", "1 таблетка за 30 хвилин до їжі"), ("Домперидон", "10 мг", "1 таблетка тричі на добу перед їжею")],
                 recs=["підняти узголів'я ліжка", "не лягати протягом 3 годин після їжі", "контроль через 8 тижнів"], bp=False),
    "ДОРС": dict(dx="Біль у нижній частині спини", code="M54.5",
                 compl=["біль у попереку з іррадіацією в сідницю", "обмеження рухів при нахилах", "ранкову скутість"],
                 hist="Біль виник {n} тижні тому після підйому важкого, до лікарів не зверталась(вся).",
                 meds=[("Мелоксикам", "15 мг", "1 таблетка на добу після їжі, 7 днів"), ("Толперизон", "150 мг", "1 таблетка двічі на добу"), ("Вітаміни групи B", "комплекс", "1 таблетка на добу")],
                 recs=["помірний руховий режим, лікувальна гімнастика", "уникати підйому тягарів та переохолодження", "консультація реабілітолога"], bp=False),
    "ГОНАРТ": dict(dx="Гонартроз, 2 стадія", code="M17.1",
                   compl=["біль у колінних суглобах при ходьбі по сходах", "хруст у суглобах", "скутість після спокою"],
                   hist="Біль у колінах турбує понад {n} років, поступово наростає.",
                   meds=[("Диклофенак гель", "1%", "наносити на ділянку суглоба двічі на добу"), ("Глюкозамін", "1500 мг", "1 саше на добу")],
                   recs=["зниження маси тіла", "лікувальна фізкультура без ударних навантажень", "рентгенограма колінних суглобів у динаміці"], bp=False),
    "ГІПОТ": dict(dx="Гіпотиреоз неуточнений", code="E03.9",
                  compl=["зниження настрою", "сухість шкіри", "набряки обличчя вранці", "зябкість", "збільшення маси тіла"],
                  hist="Гіпотиреоз виявлено {n} років тому, приймає замісну терапію.",
                  meds=[("Левотироксин", "75 мкг", "1 таблетка вранці натще за 30 хвилин до їжі")],
                  recs=["контроль ТТГ через 6-8 тижнів", "приймати левотироксин окремо від препаратів кальцію та заліза"], bp=False),
    "АНЕМ": dict(dx="Залізодефіцитна анемія неуточнена", code="D50.9",
                 compl=["слабкість", "запаморочення", "випадіння волосся", "ламкість нігтів", "задишку при навантаженні"],
                 hist="Зниження гемоглобіну виявлено при профілактичному обстеженні {n} місяці тому.",
                 meds=[("Заліза сульфат", "80 мг", "1 таблетка на добу між прийомами їжі"), ("Аскорбінова кислота", "500 мг", "1 таблетка на добу")],
                 recs=["контроль загального аналізу крові та феритину через 4 тижні", "дієта з достатньою кількістю білка тваринного походження"], bp=False),
    "ЦИСТ": dict(dx="Інфекція сечовивідних шляхів", code="N39.0",
                 compl=["часте болюче сечовипускання", "різі наприкінці сечовипускання", "тягнучий біль унизу живота"],
                 hist="Симптоми з'явились {n} дні тому, температура тіла нормальна.",
                 meds=[("Фосфоміцин", "3 г", "1 саше одноразово ввечері"), ("Канефрон", "50 мг", "2 таблетки тричі на добу")],
                 recs=["рясне пиття", "контрольний загальний аналіз сечі через 7-10 днів"], bp=False),
    "АСТМА": dict(dx="Бронхіальна астма, легкого персистуючого перебігу", code="J45.0",
                  compl=["епізоди свистячого дихання вночі", "кашель при фізичному навантаженні", "відчуття нестачі повітря"],
                  hist="Бронхіальна астма діагностована {n} років тому, загострення сезонні.",
                  meds=[("Будесонід/формотерол", "160/4,5 мкг", "по 1 інгаляції двічі на добу"), ("Сальбутамол", "100 мкг", "1-2 інгаляції за потреби")],
                  recs=["прополіскувати рот після інгаляції", "пікфлуометрія щоденно", "контроль через 3 місяці"], bp=False),
    "ШКІРА": dict(dx="Атопічний дерматит", code="L20.8",
                  compl=["свербіж шкіри", "висипання на згинальних поверхнях", "сухість шкіри"],
                  hist="Висипання рецидивують з дитинства, загострення {n} тижні тому.",
                  meds=[("Емолент", "крем", "наносити 2-3 рази на добу"), ("Мометазон", "0,1% крем", "тонким шаром 1 раз на добу, до 7 днів"), ("Цетиризин", "10 мг", "1 таблетка ввечері")],
                  recs=["уникати контакту з алергенами", "гіпоалергенна дієта", "огляд дерматолога через 2 тижні"], bp=False),
    "МІГР": dict(dx="Мігрень без аури", code="G43.0",
                 compl=["пульсівний односторонній головний біль", "нудоту під час нападу", "світлобоязнь"],
                 hist="Напади головного болю 2-3 рази на місяць протягом {n} років.",
                 meds=[("Суматриптан", "50 мг", "1 таблетка на початку нападу, повторно не раніше ніж через 2 години"), ("Магнію цитрат", "400 мг", "1 таблетка на добу")],
                 recs=["щоденник головного болю", "режим сну та харчування", "обмежити кофеїн"], bp=False),
}
ADULT = list(COND)
DETAIL_RECS = ["Режим праці та відпочинку, достатній сон.", "Уникати стресових ситуацій.", "Дотримуватись призначеної терапії без самостійних змін доз.",
               "У разі раптового погіршення самопочуття негайно звернутись за невідкладною допомогою.", "Повторна консультація за результатами обстежень."]
ALLERG = ["Алергологічний анамнез не обтяжений.", "Алергію на лікарські засоби заперечує.", "Відмічає непереносимість пеніциліну (висипання).", "Харчової алергії не відмічає."]
HABITS = ["Не палить, алкоголем не зловживає.", "Палить до 10 цигарок на добу протягом багатьох років.", "Алкоголь вживає епізодично.", "Шкідливих звичок не має."]
HEREDITY = ["Спадковість обтяжена за серцево-судинними захворюваннями.", "Спадковість не обтяжена.", "У матері цукровий діабет 2 типу.", "У батька гіпертонічна хвороба."]


# ---------------------------------------------------------------- labs
def _row(name, unit, lo, hi, dec):
    return (name, unit, lo, hi, dec)


CBC = [("Гемоглобін", "г/л", None, None, 0), ("Еритроцити", "10^12/л", 3.8, 5.2, 2), ("Гематокрит", "%", 36, 46, 0),
       ("MCV", "фл", 80, 98, 0), ("MCH", "пг", 27, 33, 1), ("Тромбоцити", "10^9/л", 150, 400, 0),
       ("Лейкоцити", "10^9/л", 4.0, 9.0, 1), ("Нейтрофіли сегментоядерні", "%", 47, 72, 0), ("Нейтрофіли паличкоядерні", "%", 1, 6, 0),
       ("Еозинофіли", "%", 0.5, 5, 1), ("Базофіли", "%", 0, 1, 1), ("Лімфоцити", "%", 19, 37, 0), ("Моноцити", "%", 3, 11, 0),
       ("ШОЕ", "мм/год", 2, 15, 0)]
BIO = [("Глюкоза", "ммоль/л", 3.9, 5.9, 1), ("Креатинін", "мкмоль/л", 53, 97, 0), ("Сечовина", "ммоль/л", 2.5, 8.3, 1),
       ("АЛТ", "Од/л", 5, 41, 0), ("АСТ", "Од/л", 5, 40, 0), ("Білірубін загальний", "мкмоль/л", 3.4, 20.5, 1),
       ("Загальний білок", "г/л", 64, 83, 0), ("С-реактивний білок", "мг/л", 0, 5, 1), ("Калій", "ммоль/л", 3.5, 5.1, 1),
       ("Натрій", "ммоль/л", 136, 145, 0), ("Сечова кислота", "мкмоль/л", 150, 420, 0), ("Феритин", "мкг/л", 15, 150, 0)]
LIPID = [("Холестерин загальний", "ммоль/л", 3.0, 5.2, 1), ("ЛПВЩ", "ммоль/л", 1.0, 2.2, 2), ("ЛПНЩ", "ммоль/л", 0.0, 3.0, 2),
         ("Тригліцериди", "ммоль/л", 0.4, 1.7, 2), ("Індекс атерогенності", "ум. од.", 1.0, 3.0, 1)]
HORM = [("ТТГ", "мкМО/л", 0.4, 4.0, 2), ("Т4 вільний", "пмоль/л", 10, 23, 1), ("Глікований гемоглобін HbA1c", "%", 4.0, 6.0, 1),
        ("Вітамін D (25-OH)", "нг/мл", 30, 100, 0)]
URINE = [("Питома вага", "г/л", 1010, 1025, 0), ("Білок", "г/л", 0, 0.033, 3), ("Глюкоза", "ммоль/л", 0, 0.8, 1),
         ("Лейкоцити", "в п/з", 0, 6, 0), ("Еритроцити", "в п/з", 0, 2, 0), ("Епітелій плоский", "в п/з", 0, 5, 0)]
COAG = [("Протромбіновий індекс", "%", 80, 120, 0), ("МНВ", "ум. од.", 0.8, 1.2, 2), ("АЧТЧ", "с", 25, 38, 0), ("Фібриноген", "г/л", 2.0, 4.0, 1)]
PANELS = {"Загальний аналіз крові": CBC, "Біохімічний аналіз крові": BIO, "Ліпідограма": LIPID, "Гормони та специфічні показники": HORM,
          "Загальний аналіз сечі": URINE, "Коагулограма": COAG}


def fmt(v, dec):
    return f"{v:.{dec}f}".replace(".", ",") if dec else str(int(round(v)))


def lab_table(rng, ctx, title, rows=None, with_flags=True):
    rows = rows or PANELS[title]
    out = [f"**{title}**", "", "| Показник | Результат | Одиниці | Референтні значення | Позначка |", "|---|---|---|---|---|"]
    for name, unit, lo, hi, dec in rows:
        if name == "Гемоглобін":
            lo, hi = (132, 164) if not ctx.pat["f"] else (118, 148)
        if hi == 0 and lo == 0:
            continue
        span = hi - lo
        r = rng.random()
        if r < 0.72:
            v, flag = lo + span * rng.uniform(0.1, 0.9), ""
        elif r < 0.86:
            v, flag = hi + span * rng.uniform(0.03, 0.4), "↑"
        else:
            v, flag = lo - span * rng.uniform(0.03, 0.3), "↓"
        if v < 0:
            v, flag = lo + span * 0.1, ""
        ref = f"{fmt(lo, dec)} - {fmt(hi, dec)}"
        out.append(f"| {name} | {fmt(v, dec)} | {unit} | {ref} | {flag} |")
    return "\n".join(out)


# ---------------------------------------------------------------- instrumental
def us_abdomen(rng):
    return ("УЗД органів черевної порожнини. Печінка: права частка " + f"{rng.randint(115, 140)} мм, контури рівні, ехогенність " +
            rng.choice(["не змінена", "дифузно підвищена", "помірно підвищена"]) + ", структура однорідна. Жовчний міхур: " +
            rng.choice(["без конкрементів, стінки не потовщені", "стінки ущільнені, конкрементів немає", "поодинокий конкремент до 6 мм"]) +
            f". Холедох {rng.randint(3, 6)} мм. Підшлункова залоза: " + rng.choice(["розміри в нормі, ехоструктура однорідна", "ехогенність підвищена, контури чіткі"]) +
            ". Селезінка не збільшена. Нирки: розміри в нормі, чашково-мискова система не розширена. Вільної рідини в черевній порожнині немає.\n"
            "Висновок: " + rng.choice(["ехоознаки жирової інфільтрації печінки", "ехографічних ознак патології не виявлено", "ехоознаки хронічного холециститу"]) + ".")


def us_thyroid(rng):
    return (f"УЗД щитоподібної залози. Права частка {rng.randint(35, 50)} x {rng.randint(11, 17)} x {rng.randint(12, 18)} мм, ліва частка "
            f"{rng.randint(35, 50)} x {rng.randint(11, 17)} x {rng.randint(12, 18)} мм, перешийок {rng.randint(2, 5)} мм. Об'єм {fmt(rng.uniform(7, 18), 1)} см3. Ехогенність " +
            rng.choice(["середня", "знижена", "помірно знижена"]) + ", структура " + rng.choice(["однорідна", "дрібнозерниста", "вогнищево неоднорідна"]) +
            ". Регіонарні лімфатичні вузли не збільшені.\nВисновок: " + rng.choice(["ехографічна картина в межах вікової норми", "дифузні зміни щитоподібної залози", "вузол правої частки TI-RADS 2"]) + ".")


def ecg(rng):
    hr = rng.randint(54, 98)
    return (f"ЕКГ у 12 відведеннях. Ритм " + rng.choice(["синусовий", "синусовий", "синусова аритмія"]) + f", ЧСС {hr} за хв. Електрична вісь серця " +
            rng.choice(["нормальна", "відхилена вліво", "горизонтальна"]) + f". PQ {rng.randint(130, 200)} мс, QRS {rng.randint(80, 110)} мс, QT {rng.randint(340, 430)} мс. " +
            rng.choice(["Ознак ішемії міокарда не виявлено.", "Неспецифічні зміни сегмента ST-T у відведеннях V4-V6.", "Поодинокі суправентрикулярні екстрасистоли.", "Ознаки гіпертрофії лівого шлуночка."]) +
            "\nВисновок: " + rng.choice(["ЕКГ без гострої патології", "помірні дифузні зміни міокарда", "порушення процесів реполяризації"]) + ".")


def xray(rng):
    return ("Рентгенографія органів грудної клітки в прямій проекції. Легеневі поля " + rng.choice(["прозорі, вогнищевих та інфільтративних тіней немає", "без свіжих вогнищевих змін, легеневий малюнок посилений в нижніх відділах", "з інфільтрацією в нижній частці справа"]) +
            ". Корені легень структурні. Синуси вільні. Серцева тінь " + rng.choice(["не розширена", "помірно розширена вліво"]) + ", аорта без особливостей.\n"
            "Висновок: " + rng.choice(["патології не виявлено", "ознаки хронічного бронхіту", "рентгенологічні ознаки пневмонії, рекомендовано контроль"]) + ".")


def echo(rng):
    return (f"Ехокардіографія. Аорта {rng.randint(28, 36)} мм, ліве передсердя {rng.randint(33, 44)} мм, КДР ЛШ {rng.randint(44, 56)} мм, КСР {rng.randint(28, 38)} мм, "
            f"товщина міжшлуночкової перегородки {rng.randint(8, 13)} мм, ФВ ЛШ {rng.randint(52, 66)}%. " +
            rng.choice(["Клапанний апарат без значущих змін.", "Мітральна регургітація 1 ст.", "Склероз стулок аортального клапана без стенозу."]) +
            " Перикард без особливостей.\nВисновок: " + rng.choice(["Скоротлива функція лівого шлуночка збережена", "Помірна гіпертрофія стінок лівого шлуночка, діастолічна дисфункція 1 типу"]) + ".")


INSTR = [us_abdomen, us_thyroid, ecg, xray, echo]
INSTR_TITLE = {us_abdomen: "Ультразвукове дослідження", us_thyroid: "Ультразвукове дослідження", ecg: "Електрокардіографія",
               xray: "Рентгенологічне дослідження", echo: "Ехокардіографія"}


# ---------------------------------------------------------------- context
class Ctx:
    def __init__(self, rng, pat, date, masks, docno, mis):
        self.rng, self.pat, self.date, self.masks = rng, pat, date, set(masks)
        self.idx = {}
        self.docno, self.mis = docno, mis
        self.age = (date - pat["dob"]).days // 365

    def ph(self, kind, key="main"):
        d = self.idx.setdefault(kind, {})
        if key not in d:
            d[key] = len(d) + 1
        return f"[{kind}_{d[key]}]"

    def has(self, kind):
        return kind in self.masks

    def g(self, m, f):
        return f if self.pat["f"] else m

    def D(self, d=None):
        return (d or self.date).strftime("%d.%m.%Y")


def age_word(n):
    if 11 <= n % 100 <= 14:
        return f"{n} років"
    return f"{n} " + {1: "рік", 2: "роки", 3: "роки", 4: "роки"}.get(n % 10, "років")


def id_lines(ctx, compact=False):
    """Identification lines for every masked kind + open demographics."""
    rng, L = ctx.rng, []
    p = ctx.pat
    dob = ctx.D(p["dob"])
    if ctx.has("ПАЦІЄНТ"):
        L.append(rng.choice(["Пацієнт: {}", "ПІБ пацієнта: {}", "Пацієнт(ка): {}"]).format(ctx.ph('ПАЦІЄНТ')))
        L.append(f"Дата народження: {dob}" if rng.random() < 0.85 else f"Вік: {age_word(ctx.age)}")
    else:
        L.append(f"Стать: {ctx.g('чол.', 'жін.')}, дата народження: {dob}" if rng.random() < 0.8 else f"{ctx.g('Чоловік', 'Жінка')}, {age_word(ctx.age)}")
    def pick(kind, opts):
        fmt_, key = rng.choice(opts)
        L.append(fmt_.format(ctx.ph(kind, key)))

    if ctx.has("НОМЕР"):
        pick("НОМЕР", [("Номер поліса: {}", "polis"), ("Номер страхового поліса: {}", "polis"), ("Номер картки пацієнта: {}", "card"),
                       ("Паспорт: {}", "pass"), ("Номер договору: {}", "contract")])
        if rng.random() < 0.18:
            L.append(f"РНОКПП: {ctx.ph('НОМЕР', 'tin')}")
    if ctx.has("ОСОБА"):
        # private non-staff persons only: staff names are open by policy, so a masked staff name would make an
        # invalid canary (a policy-following judge must NOT flag it). Fixed 17.12 after the first synthetic run.
        pick("ОСОБА", [("Супроводжуюча особа: {}", "priv"), ("Законний представник пацієнта: {}", "priv"),
                       ("Платник послуг: {}", "priv"), ("Довірена особа пацієнта: {}", "priv")])
    if ctx.has("АДРЕСА"):
        pick("АДРЕСА", [("Домашня адреса: {}", "main"), ("Місце проживання: {}", "main"), ("Адреса реєстрації: {}", "main")])
    if ctx.has("ТЕЛЕФОН"):
        pick("ТЕЛЕФОН", [("Контактний телефон: {}", "main"), ("Телефон пацієнта: {}", "main")])
    if ctx.has("EMAIL"):
        pick("EMAIL", [("Електронна пошта: {}", "main"), ("E-mail для надсилання результатів: {}", "main")])
    if ctx.has("РОДИЧ"):
        rel = ctx.rng.choice(["мати", "батько", "дружина", "чоловік", "донька", "син"]) if ctx.age > 17 else ctx.rng.choice(["мати", "батько"])
        if ctx.age > 17 and rel in ("дружина", "чоловік"):
            rel = "чоловік" if ctx.pat["f"] else "дружина"
        L.append(rng.choice(["Контактна особа ({0}): {1}", "Дані надано зі слів ({0}) {1}"]).format(rel, ctx.ph('РОДИЧ')))
    return L


def head(ctx, title, compact=False, full=False):
    rng = ctx.rng
    L = [CLINIC]
    if full:
        L.append(f"{CLINIC_ADDR}, тел. {CLINIC_TEL}")
    num = f"№ МІС {ctx.mis}" if rng.random() < 0.7 else f"Номер документа {ctx.docno}"
    L.append(f"**{title}** {num} від {ctx.D()}" if not compact else f"{title} {num} від {ctx.D()}")
    return L


def signature(ctx, spec=None):
    rng = ctx.rng
    sp = spec or rng.choice(SPEC)
    return f"\nЛікар-{sp} {doc_name(rng)}"


# ---------------------------------------------------------------- body pieces
def vitals(ctx, bp=False):
    rng = ctx.rng
    sys_ = rng.randint(135, 168) if bp else rng.randint(105, 132)
    dia = rng.randint(85, 100) if bp else rng.randint(65, 84)
    return f"АТ {sys_}/{dia} мм рт. ст., ЧСС {rng.randint(58, 96)} за хв., SpO2 {rng.randint(94, 99)}%, температура тіла 36,{rng.randint(4, 9)} °C"


def objective(ctx, bp=False, long=False):
    rng = ctx.rng
    s = (f"Стан {rng.choice(['задовільний', 'відносно задовільний', 'середньої важкості'])}. Свідомість ясна. Шкірні покриви {rng.choice(['звичайного кольору, чисті', 'бліді, чисті', 'вологі, звичайного кольору'])}. "
         f"{vitals(ctx, bp)}. Дихання {rng.choice(['везикулярне, хрипів немає', 'жорстке, поодинокі сухі хрипи'])}. Тони серця {rng.choice(['ритмічні, ясні', 'приглушені, ритмічні'])}. "
         f"Живіт {rng.choice(["м'який, неболючий при пальпації", "м'який, помірно болючий в епігастрії"])}. Печінка не виступає з-під краю реберної дуги. "
         f"Набряків {rng.choice(['немає', 'на гомілках помірні'])}. Симптом Пастернацького негативний з обох боків.")
    if long:
        s += f" Зріст {rng.randint(155, 190)} см, маса тіла {rng.randint(52, 105)} кг. Периферичні лімфатичні вузли не збільшені. Менінгеальних знаків немає. Вогнищевої неврологічної симптоматики немає."
    return s


def meds_table(rng, conds, n=None):
    rows = []
    for c in conds:
        rows += COND[c]["meds"]
    rng.shuffle(rows)
    rows = rows[: n or len(rows)]
    out = ["| № | Препарат | Доза | Спосіб прийому | Тривалість |", "|---|---|---|---|---|"]
    for i, (a, b, c) in enumerate(rows, 1):
        out.append(f"| {i} | {a} | {b} | {c} | {rng.choice(['14 днів', '1 місяць', '3 місяці', 'постійно', '7 днів'])} |")
    return "\n".join(out)


def followup(ctx):
    rng = ctx.rng
    c = COND[rng.choice(ctx.pat["conds"])]
    d = ctx.date - dt.timedelta(days=rng.randint(10, 400))
    return (f"Огляд {ctx.D(d)}. Скарги: {rng.choice(c['compl'])}, {rng.choice(['зменшились', 'без динаміки', 'посилились'])}. {vitals(ctx, c['bp'])}. "
            f"Діагноз: {c['dx']} ({c['code']}). {rng.choice(['Терапію продовжено.', 'Скориговано дозу препарату.', 'Призначено додаткове обстеження.'])} {rng.choice(DETAIL_RECS)}")


def diary_day(ctx, d, c):
    rng = ctx.rng
    return (f"{ctx.D(d)}. Стан {rng.choice(['задовільний', 'стабільний', 'середньої важкості', 'з позитивною динамікою'])}. Скарги: {rng.choice(c['compl'])}, {rng.choice(['незначні', 'зменшились', 'помірні'])}. "
            f"{vitals(ctx, c['bp'])}. {rng.choice(['Перкуторно над легенями ясний легеневий звук.', 'Дихання везикулярне.', 'Тони серця ритмічні.'])} "
            f"{rng.choice(['Лікування за планом.', 'Продовжено інфузійну терапію.', 'Корекція терапії не потрібна.', 'Додано препарат за показаннями.'])}")


def lab_extra(ctx):
    rng = ctx.rng
    t = rng.choice(list(PANELS))
    return f"Результати лабораторних досліджень від {ctx.D(ctx.date - dt.timedelta(days=rng.randint(0, 20)))}\n\n" + lab_table(rng, ctx, t)


def instr_extra(ctx):
    rng = ctx.rng
    f = rng.choice(INSTR)
    return f"Дані інструментальних досліджень від {ctx.D(ctx.date - dt.timedelta(days=rng.randint(0, 30)))}. " + f(rng)


def extra_block(ctx, kind):
    rng = ctx.rng
    w = {"consult": [(followup, 4), (lab_extra, 3), (instr_extra, 3)],
         "discharge": [(lambda c: diary_day(c, c.date - dt.timedelta(days=rng.randint(1, 20)), COND[rng.choice(c.pat["conds"])]), 6), (lab_extra, 3), (instr_extra, 2)],
         "lab": [(lab_extra, 1)], "instr": [(instr_extra, 1)],
         "rx": [(lambda c: "Додаткові вказівки: " + " ".join(rng.sample(DETAIL_RECS, 3)), 1)],
         "short": [(lambda c: rng.choice(SHORT_FILL), 1)]}[kind]
    fns, ws = zip(*w)
    return rng.choices(fns, ws)[0](ctx)


SHORT_FILL = ["Видано для пред'явлення за місцем вимоги.", "Дійсна протягом 30 днів.", "Печатка медичного центру.", "Довідку видано без зазначення діагнозу.",
              "За потреби можна звернутись повторно.", "Дійсне при пред'явленні документа, що посвідчує особу.", "Рекомендовано повторний огляд.",
              "Записано зі слів звернення.", "Копія зберігається в медичній документації.", "Результат має бути оцінений лікарем.",
              "Лікар повідомив про необхідність дотримання рекомендацій.", "Невідкладної допомоги не потребує.", "Консультацію надано в межах договору."]


# ---------------------------------------------------------------- document builders
def b_consult(ctx, target):
    rng = ctx.rng
    cs = ctx.pat["conds"]
    c = COND[cs[0]]
    L = head(ctx, "Консультація лікаря (амбулаторний прийом)", full=target > 900) + id_lines(ctx)
    L += ["", "**Скарги:** " + ((f"{ctx.g('Пацієнт', 'Пацієнтка')} {ctx.ph('ПАЦІЄНТ')} скаржиться на " if ctx.has("ПАЦІЄНТ") else f"{ctx.g('Пацієнт', 'Пацієнтка')} скаржиться на ") if rng.random() < .6 else "Скарги на ") + ", ".join(rng.sample(c["compl"], min(3, len(c["compl"])))) + "."]
    L += ["", "**Анамнез захворювання:** " + c["hist"].format(n=rng.randint(2, 15)) + f" Лікування {rng.choice(['нерегулярне', 'регулярне', 'епізодичне'])}."]
    if target > 1200:
        L += ["**Анамнез життя:** " + " ".join([rng.choice(ALLERG), rng.choice(HABITS), rng.choice(HEREDITY)]) +
              (" Супутні захворювання: " + "; ".join(COND[x]["dx"] for x in cs[1:]) + "." if len(cs) > 1 else "")]
    L += ["", "**Об'єктивно:** " + objective(ctx, c["bp"], target > 2200)]
    L += ["", f"**Діагноз:** {c['dx']} ({c['code']})." + (f" Супутній: {COND[cs[1]]['dx']} ({COND[cs[1]]['code']})." if len(cs) > 1 and target > 1200 else "")]
    if target > 1000:
        L += ["", "**План обстеження:** " + rng.choice(["загальний аналіз крові, біохімічний аналіз крові, ЕКГ", "загальний аналіз сечі, УЗД органів черевної порожнини", "ліпідограма, глюкоза крові натще, ЕКГ"]) + "."]
    L += ["", "**Рекомендації:**"] + [f"{i}. {r.capitalize() if r[0].islower() else r}." for i, r in enumerate(c["recs"], 1)]
    if target > 800:
        L += ["", "**Призначення:**", meds_table(rng, cs[:2])]
    return L, "consult"


def b_lab(ctx, target):
    rng = ctx.rng
    L = head(ctx, "Результати лабораторних досліджень", full=target > 900) + id_lines(ctx)
    L += ["", f"Дата забору біоматеріалу: {ctx.D(ctx.date - dt.timedelta(days=rng.randint(0, 2)))}", ""]
    L.append(lab_table(rng, ctx, "Загальний аналіз крові" if rng.random() < 0.6 else "Біохімічний аналіз крові"))
    return L, "lab"


def b_instr(ctx, target):
    rng = ctx.rng
    f = rng.choice(INSTR)
    L = head(ctx, f"Протокол: {INSTR_TITLE[f].lower()}", full=target > 900) + id_lines(ctx)
    L += ["", f(rng)]
    return L, "instr"


def b_discharge(ctx, target):
    rng = ctx.rng
    cs = ctx.pat["conds"]
    c = COND[cs[0]]
    n = rng.randint(5, 14)
    adm = ctx.date - dt.timedelta(days=n)
    L = head(ctx, "Виписка з історії хвороби (стаціонар денного перебування)", full=True) + id_lines(ctx)
    L += ["", f"Дата госпіталізації: {ctx.D(adm)}. Дата виписки: {ctx.D()}. Тривалість лікування: {n} днів.",
          "", f"**Діагноз при виписці:** {c['dx']} ({c['code']})." + (" Супутні: " + "; ".join(f"{COND[x]['dx']} ({COND[x]['code']})" for x in cs[1:]) + "." if len(cs) > 1 else ""),
          "", f"**Скарги при госпіталізації:** " + ", ".join(rng.sample(c["compl"], min(3, len(c["compl"])))) + ".",
          "", "**Анамнез:** " + c["hist"].format(n=rng.randint(2, 15)) + " " + rng.choice(ALLERG) + " " + rng.choice(HEREDITY),
          "", "**Стан при госпіталізації:** " + objective(ctx, c["bp"], True),
          "", "**Проведене лікування:**", meds_table(rng, cs),
          "", "**Перебіг:** " + rng.choice(["На тлі лікування стан пацієнта покращився.", "Динаміка позитивна, скарги регресували.", "Стан стабілізовано, лікування добре переносить."]),
          "", "**Стан при виписці:** " + rng.choice(["задовільний", "стабільний"]) + ". " + vitals(ctx, c["bp"]) + ".",
          "", "**Рекомендації після виписки:**"] + [f"{i}. {r[0].upper() + r[1:]}." for i, r in enumerate(c["recs"] + rng.sample(DETAIL_RECS, 2), 1)]
    return L, "discharge"


def b_rx(ctx, target):
    rng = ctx.rng
    cs = ctx.pat["conds"]
    L = head(ctx, "План медикаментозного лікування / рецептурний лист", full=target > 900) + id_lines(ctx)
    L += ["", f"Діагноз: {COND[cs[0]]['dx']} ({COND[cs[0]]['code']})", "", meds_table(rng, cs[:2])]
    return L, "rx"


def b_online(ctx, target):
    rng = ctx.rng
    c = COND[rng.choice(ctx.pat["conds"])]
    L = head(ctx, "Онлайн-консультація", compact=target < 460) + id_lines(ctx)
    L += [f"Скарги: {rng.choice(c['compl'])}, {rng.choice(c['compl'])}.", f"Рекомендації: {rng.choice(c['recs'])}; {rng.choice(c['recs'])}.",
          "Формат: відеозв'язок, очний огляд за потреби."]
    return L, "short"


def b_cert(ctx, target):
    rng = ctx.rng
    c = COND[rng.choice(ctx.pat["conds"])]
    cmp_ = target < 460
    L = head(ctx, "Довідка", compact=True) + id_lines(ctx)
    L += [rng.choice([f"Звертався(лась) до лікаря з приводу: {c['dx']} ({c['code']}).", f"Обстежено в медичному центрі, діагноз: {c['code']}.",
                      f"Перебував(ла) на амбулаторному лікуванні. Діагноз: {c['code']}."])]
    return L, "short"


def b_referral(ctx, target):
    rng = ctx.rng
    c = COND[rng.choice(ctx.pat["conds"])]
    L = head(ctx, "Направлення", compact=target < 460) + id_lines(ctx)
    L += [f"Мета: консультація лікаря-{rng.choice(SPEC)}.", f"Діагноз: {c['dx']} ({c['code']}).", f"Обґрунтування: {rng.choice(c['compl'])}."]
    return L, "short"


BUILDERS = {"consult": b_consult, "lab": b_lab, "instr": b_instr, "discharge": b_discharge, "rx": b_rx, "online": b_online,
            "cert": b_cert, "referral": b_referral}


def pick_type(rng, t):
    if t < 460:
        return rng.choices(["cert", "referral", "online", "instr", "rx"], [4, 3, 3, 1, 1])[0]
    if t < 1500:
        return rng.choices(["online", "rx", "instr", "lab", "referral", "consult", "cert"], [2, 2, 3, 3, 1, 2, 1])[0]
    if t < 3600:
        return rng.choices(["consult", "lab", "discharge", "instr", "rx"], [5, 3, 3, 1, 1])[0]
    return rng.choices(["discharge", "consult", "lab"], [5, 3, 2])[0]


def build_doc(rng, pat, date, masks, target, docno, mis):
    ctx = Ctx(rng, pat, date, masks, docno, mis)
    btype = pick_type(rng, target)
    if target < 460 and btype in ("instr", "rx"):
        btype = "cert"
    head_lines, kind = BUILDERS[btype](ctx, target)
    if target < 460:
        head_lines = [x for x in head_lines if x != ""]
    sep = "\n"
    sig = signature(ctx)
    body = sep.join(head_lines)
    # greedily add extras closest to the target
    blocks = []

    def total(bl):
        return len(sep.join([body] + bl)) + len(sig)

    for _ in range(80):
        cur = abs(total(blocks) - target)
        if total(blocks) >= target * 1.0 and cur < 12:
            break
        cands = [extra_block(ctx, kind) for _ in range(3)]
        sepr = "\n" if kind == "short" else "\n\n"
        best = min(cands, key=lambda b: abs(total(blocks + [b]) - target))
        if abs(total(blocks + [best]) - target) < cur:
            blocks.append(best)
        elif total(blocks) >= target * 0.97:
            break
    text = body + ("\n" if kind == "short" else "\n\n") * (1 if kind == "short" else 1)
    text = body
    for b in blocks:
        text += ("\n" if kind == "short" else "\n\n") + b
    text += "\n" + sig if kind == "short" else "\n" + sig
    return text, btype


# ---------------------------------------------------------------- cohort
QUANT = [(0.0, 234), (0.10, 241), (0.25, 443), (0.5, 1704), (0.75, 2375), (0.90, 3556), (0.95, 5473), (0.99, 9915), (0.995, 10300), (1.0, 27600)]


def qfun(u):
    for (u0, v0), (u1, v1) in zip(QUANT, QUANT[1:]):
        if u <= u1:
            return v0 + (v1 - v0) * (u - u0) / (u1 - u0)
    return QUANT[-1][1]


def make(rng):
    pats = []
    for i in range(N_PAT):
        f = rng.random() < 0.55
        child = rng.random() < 0.1
        year = rng.randint(2012, 2018) if child else rng.randint(1942, 2003)
        conds = ["ГРВІ", "ШКІРА"] if child else rng.sample(ADULT, rng.randint(1, 3))
        if child:
            conds = rng.sample(conds, 2)
        pats.append(dict(id=900001 + i, f=f, dob=dt.date(year, rng.randint(1, 12), rng.randint(1, 28)), conds=conds))
    # patient per doc, targets by stratified quantiles
    pat_of = [rng.randrange(N_PAT) for _ in range(N_DOCS)]
    us = [(i + 0.5) / N_DOCS for i in range(N_DOCS)]
    rng.shuffle(us)
    targets = [qfun(u) for u in us]
    masked = set(rng.sample(range(N_DOCS), 124))  # ~62%
    # per-doc mask sets
    plan = {}
    for i in sorted(masked):
        m = [k for k, p in (("ПАЦІЄНТ", 0.88), ("ОСОБА", 0.82), ("НОМЕР", 0.78)) if rng.random() < p]
        if not m:
            m = [rng.choice(["ПАЦІЄНТ", "ОСОБА", "НОМЕР"])]
        plan[i] = set(m)
    big = [i for i in sorted(masked) if targets[i] >= 700]
    for kind, n in (("АДРЕСА", 4), ("ТЕЛЕФОН", 3), ("РОДИЧ", 3), ("EMAIL", 3)):
        for i in rng.sample(big, n):
            plan[i].add(kind)
    # order docs by patient then date
    order = sorted(range(N_DOCS), key=lambda i: (pat_of[i], i))
    docs = []
    for new_pos, i in enumerate(order):
        pat = pats[pat_of[i]]
        date = dt.date(2024, 1, 10) + dt.timedelta(days=rng.randint(0, 1050))
        text, btype = build_doc(rng, pat, date, plan.get(i, set()), targets[i], rng.randint(10000, 99999), rng.randint(1000000, 9999999))
        docs.append(dict(patient_id=pat["id"], document_id=9000001 + new_pos, text=text, _t=btype))
    return docs


# ---------------------------------------------------------------- self-check
REAL_MOB = re.compile(r"\+?380\s?(50|63|66|67|68|73|91|92|93|94|95|96|97|98|99)")
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+")
PH = re.compile(r"\[(ПАЦІЄНТ|ОСОБА|РОДИЧ|НОМЕР|АДРЕСА|ТЕЛЕФОН|EMAIL)_(\d+)\]")


def self_check(docs):
    for d in docs:
        t = d["text"]
        assert not REAL_MOB.search(t), "real mobile prefix"
        for e in EMAIL.findall(t):
            assert e.endswith("example.com") or e.endswith("example.org"), e
        for s in COMMON50:
            assert s not in t, s
        for ph in re.findall(r"\[[^\]]*\]", t):
            assert PH.fullmatch(ph), ph
    assert len({d["document_id"] for d in docs}) == len(docs)


def stats(docs):
    L = sorted(len(d["text"]) for d in docs)
    q = lambda p: L[min(len(L) - 1, int(p * len(L)))]
    print("docs:", len(docs), "patients:", len({d["patient_id"] for d in docs}))
    print("length: min", L[0], "p10", q(.1), "p25", q(.25), "p50", q(.5), "p75", q(.75), "p90", q(.9), "p95", q(.95), "p99", q(.99), "max", L[-1])
    print("share > 6000 chars: %.1f%%" % (100 * sum(x > 6000 for x in L) / len(L)))
    occ, dd = Counter(), Counter()
    for d in docs:
        ks = [m.group(1) for m in PH.finditer(d["text"])]
        occ.update(ks)
        dd.update(set(ks))
    print("mask occurrences:", dict(occ))
    print("docs containing type:", dict(dd))
    print("docs with >=1 mask: %d (%.0f%%)" % (sum(bool(PH.search(d["text"])) for d in docs), 100 * sum(bool(PH.search(d["text"])) for d in docs) / len(docs)))
    print("doc types:", dict(Counter(d["_t"] for d in docs)))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rng = random.Random(SEED)
    docs = make(rng)
    self_check(docs)
    with open(sys.argv[1], "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
            for d in docs:
                gz.write((json.dumps({k: d[k] for k in ("patient_id", "document_id", "text")}, ensure_ascii=False) + "\n").encode("utf-8"))
    stats(docs)


if __name__ == "__main__":
    main()
