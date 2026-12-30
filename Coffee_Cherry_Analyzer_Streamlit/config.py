"""ปรับค่าที่นี่ก่อนแก้ algorithm ในแต่ละ Phase."""
# PHASE 1 — board layout, not a universal detector
# จำนวนช่องแต่ละแถวของบอร์ด ปรับตรงนี้เมื่อใช้บอร์ดแบบอื่น
ROWS = (11,10,11,10,11,10,11,10,11,4)
# ค่าแยกสีผลแดง ยิ่งสูงยิ่งเข้มงวด
REDNESS = 0.12
MIN_AREA_FRACTION = 0.00055
# ตำแหน่งแผ่นสี/สเกลโดยประมาณ เป็นสัดส่วนของภาพ
CARD_X = 0.55
CARD_Y = 0.795
MAX_ANALYSIS_SIDE = 1536
GRID_TOLERANCE = 0.035  # normalized image distance
# PHASE 2 — same-color black blocks repeat every 10 mm on this ruler.
RULER_REPEAT_MM = 10.0
RULER_ROI = (0.59, 0.78, 0.93, 0.90)
# PHASE 3 — exclude bright, low-saturation pixels only for color, not shape.
GLARE_VALUE_PERCENTILE = 90
GLARE_SATURATION_MAX = 0.24
MIN_COLOR_PIXELS = 50
