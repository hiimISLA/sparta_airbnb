# %%
"""
#### 사용한 라이브러리 모음
"""

# %%
import pandas as pd
import numpy as np
from shapely.geometry import Point
import geopandas as gpd
import io
import zipfile
import requests
from io import BytesIO
from dotenv import load_dotenv
import os
import ast
import optuna
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, root_mean_squared_error, r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance
import time
import math
import folium
import json

# %%
"""
#### 에어비앤비 데이터 불러오기
"""

# %%
df = pd.read_csv('2025_Airbnb_NYC_listings.csv', index_col=0)
df.head(3)

# %%
"""
#### 버스 정류장 거리 계산
"""

# %%
# MTA 버스 정류장 데이터 ZIP 파일 URL 리스트

urls = [
    "http://web.mta.info/developers/data/nyct/bus/google_transit_manhattan.zip",
    "http://web.mta.info/developers/data/nyct/bus/google_transit_bronx.zip",
    "http://web.mta.info/developers/data/nyct/bus/google_transit_brooklyn.zip",
    "http://web.mta.info/developers/data/nyct/bus/google_transit_queens.zip",
    "http://web.mta.info/developers/data/nyct/bus/google_transit_staten_island.zip"
]

all_stops = pd.DataFrame()

for url in urls:
    print(f"Downloading {url} ...")
    r = requests.get(url)
    z = zipfile.ZipFile(BytesIO(r.content))
    with z.open('stops.txt') as f:
        stops = pd.read_csv(f)
        all_stops = pd.concat([all_stops, stops], ignore_index=True)

all_stops = all_stops.drop_duplicates(subset=['stop_id'])

result = all_stops[['stop_id', 'stop_name', 'stop_lat', 'stop_lon']]

result.to_csv('bus.csv', index=False)
bus_stop = pd.read_csv('bus.csv')
bus_stop.head(3)

# %%
# SHP 파일로 변환

geometry = [Point(xy) for xy in zip(df['longitude'], df['latitude'])]
gdf_points = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
gdf_points = gdf_points.to_crs(epsg=32618)
gdf_points.to_file("lodging_points_32618.shp")
gdf_estate = gpd.read_file("lodging_points_32618.shp")
geometry1 = [Point(xy) for xy in zip(bus_stop["stop_lon"], bus_stop["stop_lat"])]
gdf_points1 = gpd.GeoDataFrame(bus_stop, geometry=geometry1, crs="EPSG:4326")
gdf_points1 = gdf_points1.to_crs(epsg=32618)
gdf_points1.to_file("bus_stop_points_32618.shp")
gdf_bus_stop = gpd.read_file("bus_stop_points_32618.shp")

# %%
# MAPBOX API를 이용한 버스정류장 거리 계산

# ----------------- 0. 토큰 -----------------
MAPBOX_TOKEN = "MAPBOX_TOKEN"
# ----------------- 1. SHP → WGS84 변환 -----------------
gdf_bus  = gpd.read_file("bus_stop_points_32618.shp").to_crs(epsg=4326)
gdf_air  = gpd.read_file("lodging_points_32618.shp").to_crs(epsg=4326)
# 버스 정류장 정보 리스트화(경도, 위도, 이름)
bus_info = [(geom.x, geom.y, name)
            for geom, name in zip(gdf_bus.geometry, gdf_bus["stop_name"])]
# ----------------- 2. 빈 DataFrame 준비 -----------------
records = []
max_radii = [5, 50, 500]                    # radiuses 단계별 목록
# ----------------- 3. 숙소별로 반복 -----------------
for idx, row in gdf_air.iterrows():
    lat, lon, lid = row["latitude"], row["longitude"], row["id"]
    # 위·경도 유효성 체크
    if pd.isna(lat) or pd.isna(lon) or lat == 0 or lon == 0:
        continue
    # 가장 가까운 버스 정류장 찾기(유클리드)
    bus_lon, bus_lat, stop_name = min(
        bus_info, key=lambda x: (lat - x[1])**2 + (lon - x[0])**2
    )
    origin = f"{bus_lon},{bus_lat}"
    dest   = f"{lon},{lat}"
    distance = None
    # 3‑1. radiuses 단계별 Directions 재시도
    for rad in max_radii:
        url = f"https://api.mapbox.com/directions/v5/mapbox/walking/{origin};{dest}"
        params = {"access_token": MAPBOX_TOKEN,
                "geometries": "geojson",
                "overview": "simplified",
                "radiuses": f"{rad};{rad}"}
        res = requests.get(url, params=params, timeout=10).json()
        if res.get("routes"):
            distance = res["routes"][0]["distance"]
            break
        time.sleep(0.2)      
    # 3‑2. Map Matching 스냅(방금까지 실패한 경우)
    if distance is None:
        match_url = f"https://api.mapbox.com/matching/v5/mapbox/walking/{origin};{dest}"
        mm = requests.get(match_url,
                        params={"access_token": MAPBOX_TOKEN, "tidy": "true"},
                        timeout=10).json()
        if mm.get("matchings"):
            coords = mm["tracepoints"]
            s_bus_lon, s_bus_lat = coords[0]["location"]
            s_lon, s_lat         = coords[1]["location"]
            origin2, dest2 = f"{s_bus_lon},{s_bus_lat}", f"{s_lon},{s_lat}"
            res2 = requests.get(
                f"https://api.mapbox.com/directions/v5/mapbox/walking/{origin2};{dest2}",
                params={"access_token": MAPBOX_TOKEN,
                        "geometries": "geojson",
                        "overview": "simplified",
                        "radiuses": "25;25"},
                timeout=10).json()
            if res2.get("routes"):
                distance = res2["routes"][0]["distance"]
    # 3‑3. 직선거리 대체(여전히 실패 시)
    if distance is None:
        R = 6371000
        φ1, φ2 = map(math.radians, [lat, bus_lat])
        Δφ     = math.radians(lat - bus_lat)
        Δλ     = math.radians(lon - bus_lon)
        a = math.sin(Δφ/2)**2 + math.cos(φ1)*math.cos(φ2)*math.sin(Δλ/2)**2
        distance = 2*R*math.asin(math.sqrt(a))
    # ----------------- 4. 결과 저장 -----------------
    records.append({"id": lid,
                    "bus_stop": stop_name,
                    "w_distance": round(distance)})
# ----------------- 5. CSV 출력 -----------------
df = pd.DataFrame(records)
df.to_csv("airbnb_bus_stop_walking_distance.csv", index=False)
dis_bus = pd.read_csv('airbnb_bus_stop_walking_distance.csv')
dis_bus.head(3)

# %%
"""
#### 지하철 거리 계산
"""

# %%
# MTA 지하철 데이터 ZIP 파일 URL 리스트

# 1. GTFS ZIP 다운로드
url = "http://web.mta.info/developers/data/nyct/subway/google_transit.zip"
response = requests.get(url)

# 2. 압축 해제
with zipfile.ZipFile(io.BytesIO(response.content)) as z:
    z.extractall("mta_gtfs")

# 3. stops.txt 불러오기 (정류장 데이터)
stops_df = pd.read_csv("mta_gtfs/stops.txt")

# 4. 위도(lat), 경도(lon)만 추출
coords_df = stops_df[['stop_id', 'stop_name', 'stop_lat', 'stop_lon']]

# CSV 파일로 저장
coords_df.to_csv("subway.csv", index=False)
subway = pd.read_csv('subway.csv')
subway.head(3)

# %%
# SHP 파일로 변환

geometry = [Point(xy) for xy in zip(df['longitude'], df['latitude'])]
gdf_points = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
gdf_points = gdf_points.to_crs(epsg=32618)
gdf_points.to_file("df_points_32618.shp", encoding="euc-kr")
gdf_estate = gpd.read_file("df_points_32618.shp")

geometry1 = [Point(xy) for xy in zip(subway["stop_lon"], subway["stop_lat"])]
gdf_points1 = gpd.GeoDataFrame(subway, geometry=geometry1, crs="EPSG:4326")
gdf_points1 = gdf_points1.to_crs(epsg=32618)
gdf_points1.to_file("subway_points_32618.shp", encoding="euc-kr")
gdf_subway = gpd.read_file("subway_points_32618.shp")

# %%
# MAPBOX API를 이용한 지하철 거리 계산

# .env 파일 불러오기
load_dotenv()

# MapBox API 키
MAPBOX_TOKEN = os.environ.get('MAPBOX_API')

# 지하철 데이터 로드 및 좌표 변환
gdf_subway = gpd.read_file("subway_points_32618.shp").to_crs(epsg=4326)
subway_info = list(zip(gdf_subway.geometry.x, gdf_subway.geometry.y, gdf_subway['stop_id']))

# 결과 리스트 초기화
valid_subway_pairs = []

# 거리 계산 
for idx, row in df.iterrows():
    dest_lat = row['latitude']
    dest_lon = row['longitude']
    id = row['id']
    if dest_lat == 0.0 or dest_lon == 0.0:
        continue

    # 가장 가까운 지하철 찾기 (유클리드 거리 기준)
    closest_subway = min(subway_info, key=lambda x: (dest_lat - x[1])**2 + (dest_lon - x[0])**2)
    subway_lon, subway_lat, subway_id = closest_subway

    # Mapbox Directions API 호출
    origin = f"{subway_lon},{subway_lat}"
    destination = f"{dest_lon},{dest_lat}"
    url = f"https://api.mapbox.com/directions/v5/mapbox/walking/{origin};{destination}"
    params = {
        "access_token": MAPBOX_TOKEN,
        "geometries": "geojson",
        "overview": "full"
    }

    try:
        response = requests.get(url, params=params)
        data = response.json()
        if 'routes' in data and data['routes']:
            distance = data['routes'][0]['distance']  # meters
            valid_subway_pairs.append({
                '숙소id': id,
                '지하철id': subway_id,
                '도보거리(m)': round(distance)
            })
    except Exception as e:
        print(f"지하철 경로 오류: {origin} → {destination} / {e}")

# 결과 DataFrame 출력
df_subway = pd.DataFrame(valid_subway_pairs)

# csv 파일로 저장
df_subway.to_csv('dis_subway.csv', index=False)
dis_subway = pd.read_csv('dis_subway.csv')
dis_subway.head(3)

# %%
"""
#### 공항 거리 계산
"""

# %%
# 뉴욕 대표 공항 데이터프레임 형태로 저장

data = {
    '공항명': ['John F. Kennedy International Airport', 
             'LaGuardia Airport', 
             'Newark Liberty International Airport'],
    '코드': ['JFK', 'LGA', 'EWR'],
    'latitude': [40.645312, 40.777251, 40.688958],
    'longitude': [-73.779616, -73.874129, -74.176941]
}

airport = pd.DataFrame(data)
airport

# %%
# SHP 파일로 변환

geometry = [Point(xy) for xy in zip(df['longitude'], df['latitude'])]
gdf_points = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
gdf_points = gdf_points.to_crs(epsg=5179)
gdf_points.to_file("df_points_5179.shp", encoding="euc-kr")
gdf_estate = gpd.read_file("df_points_5179.shp")

geometry1 = [Point(xy) for xy in zip(airport["longitude"], airport["latitude"])]
gdf_points1 = gpd.GeoDataFrame(airport, geometry=geometry1, crs="EPSG:4326")
gdf_points1 = gdf_points1.to_crs(epsg=5179)
gdf_points1.to_file("airport_points_5179.shp", encoding="euc-kr")
gdf_airport = gpd.read_file("airport_points_5179.shp")

# %%
# MAPBOX API를 이용한 지하철 거리 계산

# .env 파일 불러오기
load_dotenv()

# Mapbox API 키
MAPBOX_TOKEN = os.environ.get('MAPBOX_API')

# 공항 데이터 로드 및 좌표 변환
gdf_airport = gpd.read_file("airport_points_5179.shp").to_crs(epsg=4326)
airport_info = list(zip(gdf_airport.geometry.x, gdf_airport.geometry.y, gdf_airport['코드']))

# 결과 리스트 초기화
valid_airport_pairs = []

# 거리 계산 
for idx, row in df.iterrows():
    dest_lat = row['latitude']
    dest_lon = row['longitude']
    id = row['id']
    if dest_lat == 0.0 or dest_lon == 0.0:
        continue

    # 가장 가까운 공항 찾기 (유클리드 거리 기준)
    closest_airport = min(airport_info, key=lambda x: (dest_lat - x[1])**2 + (dest_lon - x[0])**2)
    airport_lon, airport_lat, airport_id = closest_airport

    # Mapbox Directions API 호출
    origin = f"{airport_lon},{airport_lat}"
    destination = f"{dest_lon},{dest_lat}"
    url = f"https://api.mapbox.com/directions/v5/mapbox/driving/{origin};{destination}"
    params = {
        "access_token": MAPBOX_TOKEN,
        "geometries": "geojson",
        "overview": "full"
    }

    try:
        response = requests.get(url, params=params)
        data = response.json()
        if 'routes' in data and data['routes']:
            distance = data['routes'][0]['distance']  # meters
            valid_airport_pairs.append({
                '숙소id': id,
                '공항': airport_id,
                '자동차거리(m)': round(distance)
            })
    except Exception as e:
        print(f"공항 경로 오류: {origin} → {destination} / {e}")

# 결과 DataFrame 출력
df_airport = pd.DataFrame(valid_airport_pairs)
display(df_airport)

# csv 파일로 저장
df_airport.to_csv('dis_airport.csv', index=False)
dis_airport = pd.read_csv('dis_airport.csv')
dis_airport.head(3)

# %%
"""
#### MapBox 거리 계산 데이터 전처리
"""

# %%
dis_subway = dis_subway.rename(columns={'도보거리(m)':'walk_subway(m)', '숙소id':'id'}).drop('지하철id', axis=1)
dis_bus = dis_bus.rename(columns={'w_distance':'walk_bus(m)'}).drop('bus_stop', axis=1)
dis_airport = dis_airport.rename(columns={'자동차거리(m)':'car_airport(m)', '숙소id':'id'}).drop('공항', axis=1)

# %%
df_merged = pd.merge(dis_subway, dis_bus, on='id', how='left')
distance = pd.merge(df_merged, dis_airport, on='id', how='left')

# %%
distance.to_csv('mapbox.csv', index=False)

# %%
"""
#### 에어비앤비 데이터에 mapbox 데이터 추가
"""

# %%
distance = pd.read_csv('mapbox.csv')
distance.head(3)

# %%
# 에어비앤비에 버스정류장, 지하철, 공항 거리 컬럼 추가
my_df = pd.merge(df, distance, on='id', how='left')

# %%
"""
#### 'amenities' 컬럼 catboost의 text_features에 사용할 수 있게 변환
"""

# %%
my_df['amenities'] = my_df['amenities'].apply(ast.literal_eval)

# amenities 항목에서 키워드를 추출
def extract_keywords(amenities_list, keywords):
    found = []
    seen = set()
    for item in amenities_list:
        lower_item = item.lower()
        for keyword in keywords:
            if keyword in lower_item and keyword not in seen:
                found.append(keyword)
                seen.add(keyword)
                break  
    return found

# 키워드 정의
keywords = [
    # 필수 시설 (Living Essentials)
    "wifi", # fast wifi, pocket wifi 포함
    "heating", # central heating, radiant heating, heating - split type ductless system, portable heater 포함
    "air conditioning", # central air conditioning, window ac unit, portable air conditioning, ac - split type ductless system 포함
    "hot water",
    "essentials", # 수건, 침구, 비누, 화장지 등 기본 품목
    "kitchen",
    "kitchenette", # 간이 주방

    # 주방 및 식사 (Kitchen & Dining)
    "refrigerator", # frigidaire refrigerator, no name refrigerator, ge refrigerator, whirlpool refrigerator, samsung refrigerator, liebher refrigerator, lg refrigerator, beratazzoni refrigerator, jenn-air refrigerator, each guest has a shelf in fridge refrigerator, ikea, undercounter refrigerator, emerson mini fridge in private room refrigerator, general electric refrigerator, shelf area in the fridge refrigerator, summit refrigerator, mini fridge, wine fridge, sub-zero refrigerator, stainless steel refrigerator, whirlpool refrigerator, americana refrigerator, ge profile refrigerator, mini-fridge refrigerator, samsung refrigerator, ge refrigerator 포함
    "oven", # single oven, no name oven, thermador stainless steel oven, cuisimarte convention compact mini oven stainless steel single oven, samsung stainless steel oven, american range oven, stainless steel oven, bertazzoni. stainless steel single oven, kenmore oven, ge stainless steel oven, lg stainless steel oven, general electric stainless steel oven, delonghi stainless steel double oven, summit stainless steel oven, bosch oven, wolf oven, miele oven, premier stainless steel oven, viking stainless steel oven, ge stainless steel oven, stainless steel single oven, ge oven 포함
    "stove", # gas stove, induction stove, steal gas stove, jennair gas stove, other stainless steel gas stove, ge stainless steel gas stove, electric stove, viking stainless steel gas stove, stainless steel gas stove, american range gas stove, kitchenaid stainless steel gas stove, miele stainless steel gas stove, lg stove, welbilt gas stove, bertazzoni stainless steel gas stove, stainless steel electric stove, beratazzoni stove, light cooking only. no baking gas stove, stainless steel gas stove, other induction stove, lg stainless steel stove, miele gas stove, other gas stove, stainless steel gas stove, very light cooking only! gas stove, delonghi stainless steel gas stove, summit stainless steel gas stove, bosch stove, wolf stove, premier 36\" stainless steel stove, electric stove, whirlpool gas stove, viking 6-burner stainless steel gas stove, kenmore gas stove, electric stove, aeg gas stove, ge gas stove, gaggenau stainless steel gas stove, stainless steel gas stove, ge electric stove 포함
    "microwave",
    "coffee maker", # drip coffee maker, french press, keurig coffee machine, nespresso, pour-over coffee, espresso machine, single-serve coffee maker, aeropress, moka pot, chemex, siphon, vietnamese coffee maker, k-cup coffee maker, tassimo coffee maker, espresso maker, smart coffee maker, nespresso vertuo, nespresso original 포함
    "dishes and silverware",
    "cooking basics",
    "toaster",
    "dishwasher",
    "dining table",
    "baking sheet",
    "blender",
    "hot water kettle",
    "rice maker",
    "bread maker",
    "private outdoor kitchen", # 야외 주방
    "trash compactor", # 음식물 처리기
    "grill", # indoor grill, teppanyaki grill 포함

    # 욕실 및 세탁 (Bathroom & Laundry)
    "shampoo", # hotel shampoo, assorted shampoo, shampoo/conditioner provided for first night. shampoo, l'oreal paris elvive total repair shampoo, there is shampoo and soap in the bathroom for the first few days but for long term stays ( more than 3 days) guests should have all their own toiletries for the month. shampoo, organic shampoo, paraben-free shampoo, kiel’s shampoo, public goods shampoo, pantane (all in one) shampoo, greetings kit shampoo, alpine provisions shampoo, vo5 shampoo, asprey from the ritz carlton shampoo, beekind - no parabens. cruelty free. biodegradable shampoo, suave shampoo, dove shampoo 포함
    "conditioner", # depends on what i am using - sometimes low or high end conditioner, generic conditioner, hair conditioner conditioner, basic conditioner, suave conditioner, hotel brand conditioner, assorted conditioner, shampoo/conditioner provided for the first 3 nights conditioner, olaplex conditioner, l'oreal paris elvive total repair conditioner, shampoo & conditioner combo conditioner, varies conditioner, body lotion, mitsubishi 2 split ac units, 9,000 btu in the bedroom and 12,000 btu in the living room conditioner, organic conditioner, paraben-free conditioner, kiel’s conditioner, public goods conditioner, lg conditioner, varies conditioner, greetings kit conditioner, alpine provisions conditioner, beekind - no parabens. cruelty free. biodegradable conditioner, asprey from the ritz carlton conditioner, vo5 conditioner, pantene conditioner, suave conditioner 포함
    "body soap", # shower gel, dove body soap, generic body soap, varies but tend to keep it as natural as possible. body soap, body gel body soap, dr bronners body soap, everybody body soap, suave body soap, usually dove body soap, aveeno body soap, assorted body soap, dove sensitive skin bodywash body soap, aveeno body soap, yardley lavender soap bar body soap, dove or olay body soap, kiehl’s, dr. bronner’s body soap, alba organic body soap, organic body soap, natural body soap, freesens, a french brand made 100% with marseille soap body soap, for sensitive skin body soap, dove, irish spring, or other market brands body soap, olay body soap, public goods body soap, ciel or similar body soap, standard body soap, everyone body soap, greetings kit body soap, beekind - no parabens. cruelty free. biodegradable body soap, dr. bronner’s - pure-castile soap body soap, dove body soap, asprey from the ritz carlton body soap, irish spring body soap, dr. teals body soap 포함
    "hair dryer",
    "bathtub",
    "bidet",
    "washer", # free washer - in unit, paid washer - in building, paid washer, free washer - in building, washer – in unit, free washer - in building, paid washer - in building, free washer, combo washer/dryer, washer – in building 포함
    "dryer", # free dryer - in unit, paid dryer - in building, paid dryer, dryer - in unit, free dryer - in unit, dryer – in unit, free dryer - in building, paid dryer - in building, free dryer, combo washer/dryer, dryer – in building 포함
    "laundromat nearby", # 숙소 내 없더라도 유용한 정보
    "cleaning products",
    "drying rack for clothing",
    "toilet paper", # 새로운 키워드: 화장지
    "towels", # 새로운 키워드: 수건
    "soap", # 새로운 키워드: 비누

    # 침실 및 휴식 (Bedroom & Comfort)
    "bed linens",
    "hangers",
    "extra pillows and blankets",
    "clothing storage", # closet, wardrobe, dresser, walk-in closet 포함
    "room-darkening shades",
    "portable fans",
    "mosquito net",
    "crib", # pack n play/travel crib, crib - always at the listing, pack n play/travel crib - available upon request, standalone high chair 포함
    "high chair",
    "children books and toys", # children's books and toys for ages 2-5 years old, 5-10 years old, and 10+ years old, children’s books and toys for ages 0-2 years old and 2-5 years old 포함
    "children dinnerware",
    "baby bath",
    "baby safety gates",
    "outlet covers",
    "fireplace guards",
    "baby monitor",
    "children playroom",
    "changing table",
    "window guards",
    "table corner guards", # 탁자 모서리 보호대
    "blackout curtains", # 새로운 키워드: 암막 커튼

    # 엔터테인먼트 및 업무 (Entertainment & Work)
    "tv", # hdtv, tv with amazon prime video, apple tv, etc. 모든 tv 유형 포함 (13 inch hdtv, 24 inch hdtv, 26 inch tv, 32 inch hdtv, 37 inch hdtv, 40 inch tv, 42 inch hdtv, 43 inch hdtv, 45 inch hdtv, 48 inch hdtv, 50 inch hdtv, 52 inch hdtv, 55 inch hdtv, 60 inch hdtv, 65 inch tv, 70 inch hdtv, dvd player, hulu, roku, disney+, hbo max, netflix, premium cable, standard cable, fire tv, chromecast, smart tv, cable tv, antenna tv 포함)
    "dedicated workspace",
    "books and reading material",
    "record player",
    "sound system", # bose sound system, klipsch sound system, jbl bluetooth sound system, sonos sound system, sonos and krk bluetooth sound system, sound system with aux, alexa bluetooth echo dot sound system, airplay sound system, bluetooth sound system, pioneer sound system with aux, sony sound system with aux, boombox radio w/cd sound system, apple sound system, unknown at time of posting sound system with bluetooth and aux, onkyo sound system with aux, onkyo bluetooth sound system, homepod bluetooth sound system, google home sound system, marshall sound system, bosch bluetooth sound system, pionner sound system with aux, alexa bluetooth sound system, sony bluetooth sound system, yamaha bluetooth sound system 포함
    "game console", # ps4, nintendo switch, nintendo wii, ps5, xbox 360, nintendo wii u, ps3, ps2, xbox one, retro console 포함
    "board games",
    "piano", # 고가 어메니티
    "ping pong table", # 게임/스포츠
    "pool table",
    "ethernet connection",
    "movie theater",
    "projector", # 새로운 키워드: 프로젝터
    "printer", # 새로운 키워드: 프린터

    # 안전 및 보안 (Safety & Security)
    "smoke alarm",
    "carbon monoxide alarm",
    "fire extinguisher",
    "first aid kit",
    "lockbox",
    "exterior security cameras", # 보안 관련
    "smart lock",
    "keypad",
    "safe",
    "noise decibel monitors", # 소음 데시벨 모니터
    "security system", # 새로운 키워드: 보안 시스템

    # 야외 및 레저 (Outdoor & Leisure)
    "bbq grill", # charcoal, gas, private bbq grill 포함
    "outdoor furniture",
    "private patio or balcony", # shared patio or balcony, patio or balcony 포함
    "private backyard", # fully fenced, shared backyard - fully fenced, backyard, shared backyard, private backyard - not fully fenced 포함
    "outdoor dining area",
    "garden view",
    "city skyline view",
    "waterfront",
    "river view",
    "park view",
    "pool", # shared pool, shared outdoor pool - available seasonally, open 24 hours, infinity, saltwater, private pool, shared indoor pool - available all year, open specific hours, heated 포함
    "hot tub", # private hot tub, shared hot tub 포함
    "gym", # shared gym, shared gym in building, shared gym nearby, private gym in building 포함
    "bikes", # 자전거
    "hammock",
    "beach essentials",
    "sun loungers",
    "courtyard view",
    "bay view",
    "beach view",
    "ocean view",
    "sea view",
    "marina view",
    "boat slip",
    "fire pit",
    "shared beach access",
    "kayak",
    "outdoor playground", # 야외 놀이터
    "lake access", # 호수 접근
    "beach access – beachfront", # 해변 접근성 (해변 바로 앞)
    "golf cart", # 새로운 키워드: 골프 카트
    "ski-in/ski-out", # 새로운 키워드: 스키장 직접 접근
    "tennis court", # 새로운 키워드: 테니스 코트
    "volleyball court", # 새로운 키워드: 배구 코트
    "valley view", # 새로운 키워드: 계곡 뷰

    # 기타 편의시설 (Other Conveniences)
    "elevator",
    "free street parking",
    "free parking on premises", # free driveway parking on premises – 1 space, free driveway parking on premises – 2 spaces 포함
    "paid parking off premises", # paid street parking off premises 포함
    "paid parking lot off premises",
    "paid parking garage off premises", # paid parking garage on premises – 1 space 포함
    "paid valet parking on premises",
    "luggage dropoff allowed",
    "single level home", # 단층 주택
    "self check-in",
    "pets allowed",
    "private entrance",
    "iron",
    "exercise equipment", # free weights, yoga mat, elliptical, stationary bike, treadmill, rowing, workout bench 포함
    "indoor fireplace", # wood-burning, electric 포함
    "private living room",
    "resort access",
    "ev charger", # level 2, tesla only 포함
    "concierge", # 새로운 키워드: 컨시어지
    "disabled access", # 새로운 키워드: 장애인 편의시설
    "wheelchair accessible", # 새로운 키워드: 휠체어 접근 가능

    # 서비스 측면 키워드 (Service-oriented Keywords - 가격 영향 고려)
    "long term stays allowed",
    "host greets you",
    "cleaning available during stay",
    "smoking allowed",
    "babysitter recommendations",
    "building staff",
    "breakfast",
    "housekeeping available", # 하우스키핑
    "chef service", # 새로운 키워드: 셰프 서비스
    "private chef", # 새로운 키워드: 전용 셰프
    "event friendly", # 새로운 키워드: 행사 개최 가능
]

# 새 컬럼 생성
my_df['amenity_categories'] = my_df['amenities'].apply(lambda x: extract_keywords(x, keywords))
my_df = my_df.drop('amenities', axis=1)

# %%
# catboost가 인식 가능한 text_features로 변환
def preprocess_amenity(text):
    if isinstance(text, (list, np.ndarray, pd.Series)):
        return " ".join(str(item).strip().replace(" ", "_") for item in text)
    
    if pd.isna(text):
        return 'missing'

    try:
        items = ast.literal_eval(text)
        if isinstance(items, list):
            return " ".join(str(item).strip().replace(" ", "_") for item in items)
        else:
            return str(text).strip().replace(" ", "_")
    except:
        return str(text).strip().replace(" ", "_")

my_df['amenity_categories'] = my_df['amenity_categories'].apply(preprocess_amenity)

# %%
"""
#### 최종적으로 사용할 컬럼 선정 후 데이터프레임 생성
"""

# %%
# 컬럼 선정, df 생성
columns = ['room_type', 'longitude', 'latitude', 'accommodates', 'minimum_nights','maximum_nights', 'bedrooms', 'bathrooms', 'neighbourhood_cleansed', 'neighbourhood_group_cleansed', 'review_scores_rating', 'beds', 'instant_bookable', 'price', 'walk_subway(m)', 'walk_bus(m)', 'car_airport(m)', 'amenity_categories']
final_df = my_df[columns]
final_df.head(3)

# %%
"""
#### 가격 데이터 전처리 시 지역별 데이터 손실 현황
"""

# %%
# 가격 이상치 처리에 따라서 버려질 행과 유지될 행 구분하는 컬럼 생성

after_df = final_df.copy()


# 진행될 가격 전처리
after_df['price'] = after_df['price'].replace(r'[\$,]', '', regex=True).astype('float')

Q1 = after_df['price'].quantile(0.25)
Q3 = after_df['price'].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR
under_bound = Q1 - 1.5 * IQR
after_df['dataf'] = after_df['price'].apply(lambda x: 'dropdata' if (x > upper_bound) | (x < 37) else 'keepdata')

# %%
geo_df = after_df.groupby(['neighbourhood_group_cleansed', 'dataf']).size().reset_index()
geo_df.columns = ['neighbourhood_group_cleansed', 'dataf', 'cnt']
geo_df

# %%
df_vs = geo_df.pivot(index='neighbourhood_group_cleansed', columns='dataf', values='cnt')
df_vs['vs'] = df_vs['dropdata']-df_vs['keepdata'] < 0
df_vs['vs'] = df_vs['vs'].astype(float)
df_vs = df_vs.reset_index()
df_vs

# %%
df_mn = final_df.pivot_table(index='neighbourhood_group_cleansed', values=['latitude', 'longitude'], aggfunc='mean')
df_mn = df_mn.reset_index()
df_mn.head()

# %%
df_vs_mn = df_vs.merge(df_mn, how='inner', left_on='neighbourhood_group_cleansed', right_on='neighbourhood_group_cleansed')
df_vs_mn.head()

# %%
# 구별 위도와 경도 : 각 지역의 위도와 경도를 가져와 평균 값을 구해서 사용

for i in df_vs_mn.index:
    sub_long = df_vs_mn.loc[i, 'longitude']
    sub_lat = df_vs_mn.loc[i, 'latitude']

    print(df_vs_mn.loc[i, 'neighbourhood_group_cleansed'], sub_lat, sub_long)

# %%
# 데이터 손실 현황 

geo_path = 'nyc_geojson.json'

geo_json = json.load(open(geo_path, encoding="utf-8"))
geo_json["features"][0]['properties']["BoroName"]

map_center_lat = final_df['latitude'].mean()
map_center_lon = final_df['longitude'].mean()

m = folium.Map(location=[map_center_lat, map_center_lon], zoom_start=12)

folium.Choropleth(
    geo_data=geo_json,
    name='choropleth',
    data=df_vs,
    columns=['neighbourhood_group_cleansed', 'vs'],
    key_on='feature.properties.BoroName',
    fill_color='BuGn',
    fill_opacity=0.7,
    line_opacity=0.5,
    line_color='#000000',
    line_weight=3,
).add_to(m)

for i in df_vs_mn.index:
    sub_long = df_vs_mn.loc[i, "longitude"]
    sub_lat = df_vs_mn.loc[i, "latitude"]
    
    cafes = ["dropdata", "keepdata"]
    for cafe in cafes:
        cafe_count = df_vs_mn.loc[i, cafe]
        
        gu = df_vs_mn.loc[i, "neighbourhood_group_cleansed"]
        tooltip = f"{gu} {cafe} : {cafe_count}"
        
        radius = np.sqrt(cafe_count) * 1
        
        if cafe == "keepdata":
            color = "blue"
            sub_long = sub_long + 0.01
        else:
            color = "red"
            
            
        folium.CircleMarker([sub_lat, sub_long],
                            radius=radius,
                            color=color,
                            fill=True,
                            tooltip=tooltip,
                           ).add_to(m)
        
m

# %%
"""
#### 가격 컬럼 전처리
"""

# %%
# 가격 데이터 범주형 -> 수치형 전환
final_df['price'] = final_df['price'].replace(r'[\$,]', '', regex=True).astype('float')



# 가격 이상치 제거
Q1 = final_df['price'].quantile(0.25)
Q3 = final_df['price'].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR
under_bound = Q1 - 1.5 * IQR
final_df = final_df[(final_df['price'] >= 37) & (final_df['price'] <= upper_bound)]

# %%
"""
#### 전체 데이터 전처리
"""

# %%
# 이상치 & 결측치 처리

# 'maxium_nights' 이상치 -> 1126 이상은 제거 총 4행
final_df = final_df[final_df['maximum_nights'] < 1126]

# 'beds' 이상치 -> 침대개수는 9 미만
final_df = final_df[final_df['beds'] < 9]

# 'bedrooms' 이상치 -> 침실 수 7개 미만
final_df = final_df[final_df['bedrooms'] < 7]

# bathrooms 결측치 중앙값으로 채우기
final_df['bathrooms'] = final_df['bathrooms'].fillna(final_df['bathrooms'].median())

# 'instant_bookable' boolean type으로 변경
final_df['instant_bookable'] = final_df['instant_bookable'].replace({'t': True, 'f': False}).astype(bool)

# %%
"""
#### 모델 성능 평가 준비
"""

# %%
# 입력(X), 타깃(y) 분리
X = final_df.drop('price', axis=1)
y = np.log1p(final_df['price'])

# 범주형 변수 자동 탐지
categorical_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
cat_features_idx = [X.columns.get_loc(col) for col in categorical_cols]

# 결측치 처리 
X[categorical_cols] = X[categorical_cols].fillna('missing')

# 텍스트 피처 
text_features = ['amenity_categories']

# train, test 분리
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# %%
"""
#### optuna를 이용한 최적의 파라미터 찾기
"""

# %%
def objective(trial):
    param = {
        'iterations': trial.suggest_int('iterations', 2000, 4000),
        'depth': trial.suggest_int('depth', 4, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.008, 0.07, log=True),
        'l2_leaf_reg': trial.suggest_int('l2_leaf_reg', 2, 12),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0.2, 1.0),
        'border_count': trial.suggest_int('border_count', 135, 200),
        'early_stopping_rounds': 100,
        'use_best_model': True,
        'verbose': False,
        'random_state': 42
    }

    model = CatBoostRegressor(**param)
    model.fit(X_train, y_train, eval_set=(X_test, y_test), cat_features=cat_features_idx, text_features=text_features)
    y_pred = model.predict(X_test)
    y_train_pred = model.predict(X_train)

    y_train_actual = np.nan_to_num(np.expm1(y_train), nan=0.0, posinf=0.0, neginf=0.0)
    y_test_actual = np.nan_to_num(np.expm1(y_test), nan=0.0, posinf=0.0, neginf=0.0)
    y_train_pred = np.nan_to_num(np.expm1(y_train_pred), nan=0.0, posinf=0.0, neginf=0.0)
    y_test_pred = np.nan_to_num(np.expm1(y_pred), nan=0.0, posinf=0.0, neginf=0.0)

    train_mae = mean_absolute_error(y_train_actual, y_train_pred)
    train_r2 = r2_score(y_train_actual, y_train_pred)

    test_mae = mean_absolute_error(y_test_actual, y_test_pred)
    test_r2 = r2_score(y_test_actual, y_test_pred)

    print(f"[Trial {trial.number}] MAE: {train_mae:.4f} / R2: {train_r2:.4f}")
    print(f"[Trial {trial.number}] MAE: {test_mae:.4f} / R2: {test_r2:.4f}")
    return test_mae

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=30)

print('Best trial:')
trial = study.best_trial
print(trial)

print('Best MAE:', study.best_value)
print('Params: ')
for key, value in trial.params.items():
    print(f'{key}: {value}')

# %%
"""
#### catboost를 이용한 모델 성능평가
"""

# %%
model = CatBoostRegressor(iterations=3049, depth=7, learning_rate=0.016124356582299097, l2_leaf_reg=2, bagging_temperature=0.5876999108727793, 
                          border_count=196, random_state=42, cat_features=cat_features_idx, text_features=text_features, early_stopping_rounds=100, verbose=0)
model.fit(X_train, y_train, eval_set=(X_test, y_test))

y_pred = model.predict(X_test)
y_pred_train = model.predict(X_train)

y_train_actual = np.nan_to_num(np.expm1(y_train), nan=0.0, posinf=0.0, neginf=0.0)
y_test_actual = np.nan_to_num(np.expm1(y_test), nan=0.0, posinf=0.0, neginf=0.0)
y_train_pred = np.nan_to_num(np.expm1(y_pred_train), nan=0.0, posinf=0.0, neginf=0.0)
y_test_pred = np.nan_to_num(np.expm1(y_pred), nan=0.0, posinf=0.0, neginf=0.0)

exp_mse = mean_squared_error(y_test_actual, y_test_pred)
exp_rmse = root_mean_squared_error(y_test_actual, y_test_pred)
exp_r2 = r2_score(y_test_actual, y_test_pred)
exp_mape = np.mean(np.abs((y_test_actual - y_test_pred) / y_test_actual)) * 100
exp_mae = mean_absolute_error(y_test_actual, y_test_pred)

exp_mse_tr = mean_squared_error(y_train_actual, y_train_pred)
exp_rmse_tr = root_mean_squared_error(y_train_actual, y_train_pred)
exp_r2_tr = r2_score(y_train_actual, y_train_pred)
exp_mape_tr = np.mean(np.abs((y_train_actual - y_train_pred) / y_train_actual)) * 100
exp_mae_tr = mean_absolute_error(y_train_actual, y_train_pred)

print('--- test ---')
print(f"MSE:  {exp_mse:.4f}")
print(f"RMSE: {exp_rmse:.4f}")
print(f"MAE: {exp_mae:.4f}")
print(f"R2_SCORE: {exp_r2:.4f}")
print(f"MAPE: {exp_mape:.2f}%")

print('\n--- train ---')
print(f"MSE:  {exp_mse_tr:.4f}")
print(f"RMSE: {exp_rmse_tr:.4f}")
print(f"MAE: {exp_mae_tr:.4f}")
print(f"R2_SCORE: {exp_r2_tr:.4f}")
print(f"MAPE: {exp_mape_tr:.2f}%")



# %%
"""
#### 최종 모델을 이용한 중요변수 출력, 변수 변동성 확인
"""

# %%
# 중요변수 뽑기

importances = model.get_feature_importance()
feature_scores = list(zip(X.columns, importances))
important_features = sorted(feature_scores, key=lambda x: x[1], reverse=True)

print("🔎 중요한 변수:")
for feature, score in important_features:
    print(f"{feature}: {score:.4f}")

# %%
# 변수 변동성 확인 -> 변동성 없다면 삭제
result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, scoring='neg_root_mean_squared_error')

importances = result.importances_mean
std = result.importances_std
features = X_test.columns

for i in importances.argsort()[::-1]:
    print(f"{features[i]}: {importances[i]:.4f} ± {std[i]:.4f}")

# %%
"""
#### 직접 값을 입력해서 가격 예측
"""

# %%
# 1) 테스트셋 예측값 계산
y_test_pred_log = model.predict(X_test)
y_test_pred = np.expm1(y_test_pred_log)  # 역변환
y_test_actual = np.expm1(y_test)

# 2) 잔차 계산 (실제값 - 예측값)
residuals = y_test_actual - y_test_pred

# 3) 잔차 표준편차 계산
std_residual = np.std(residuals)

# 새 데이터 예시 (컬럼명, 순서, 타입 맞춤)
new_sample = {
    'room_type': ['Private room'],                  # 범주형(str)
    'longitude': [-73.99439],                           # 실수(float)
    'latitude': [40.71388],                             # 실수(float)
    'accommodates': [2],                               # 정수(int)
    'minimum_nights': [1],                             # 정수(int)
    'maximum_nights': [1125],                            # 정수(int)
    'bedrooms': [1.0],                                   # 정수(int)
    'bathrooms': [1.0],                                  # 실수(float)
    'neighbourhood_cleansed': ['Chinatown'],            # 범주형(str)
    'neighbourhood_group_cleansed': ['Manhattan'],     # 범주형(str)
    'review_scores_rating': [4.00],                      # 정수(int)
    'beds': [1.0],                                       # 정수(int)
    'instant_bookable': [False],                        # bool
    'walk_subway(m)': [400],                             # 정수(int) 
    'walk_bus(m)': [300],                             # 실수(float) 
    'car_airport(m)': [16000],                             # 실수(float) 
    'amenity_categories': ['Air conditioning']            # 범주형(str)
}

# DataFrame 생성
new_df_sample = pd.DataFrame(new_sample)

# 학습 때 사용한 X 컬럼 순서로 맞추기
new_df_sample = new_df_sample[X.columns]

# 예측 (model은 학습 완료된 모델)
pred_log = model.predict(new_df_sample)
pred_price = np.expm1(pred_log)

# 오차범위 
lower_bound = np.maximum(0, pred_price - 0.5 * std_residual)
upper_bound = pred_price + 0.5 * std_residual

print(f"예측 가격: {pred_price[0]:.2f}")
print(f"예측 오차범위: [{lower_bound[0]:.2f}, {upper_bound[0]:.2f}]")
