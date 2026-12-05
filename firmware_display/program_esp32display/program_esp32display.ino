// #include <lvgl.h>
// #include <Arduino_GFX_Library.h>
// #include <Wire.h>
// #include <TAMC_GT911.h>
// #include <WiFi.h>
// #include <PubSubClient.h>
// #include <ArduinoJson.h>
// #include <float.h>
// #include <math.h>
// #include <limits.h>
// #include <stdio.h>
// #include <string.h>

// #include "ui.h" // File export dari SquareLine Studio

// // ==============================================================================
// // 1. PENGATURAN KURSOR VISUAL (TITIK MERAH)
// // ==============================================================================
// // Ubah ke 'false' jika sentuhan sudah pas dan Anda ingin menyembunyikan titik merah
// const bool SHOW_CURSOR = true; 

// // ==============================================================================
// // 2. PENGATURAN WIFI & MQTT
// // ==============================================================================
// const char* ssid = "Nama_WIFI";          
// const char* password = "Password_WIFI"; 
// const char* mqtt_server = "broker.emqx.io";  
// const int mqtt_port = 1883;
// const char* mqtt_topic = "polman/maestro/data"; 

// WiFiClient espClient;
// PubSubClient client(espClient);
// unsigned long lastReconnectAttempt = 0;

// // ==============================================================================
// // 3. MAPPING WIDGET SQUARELINE
// // ==============================================================================
// #define UI_ARC_SUHU         ui_Arc1
// #define UI_CHART_SUHU       ui_Chart3
// #define UI_ARC_GETARAN      ui_Arc7
// #define UI_CHART_GETARAN    ui_Chart6
// #define UI_ARC_ARUS         ui_Arc2
// #define UI_CHART_ARUS       ui_Chart1
// #define UI_ARC_RPM          ui_Arc6
// #define UI_CHART_RPM        ui_Chart2

// #define UI_ARC_MACH_STAT    ui_Arc4
// #define UI_LBL_MACH_STAT    ui_Label25
// #define UI_LBL_MACH_PERCENT ui_Label28
// #define UI_ARC_PROD_STAT    ui_Arc5
// #define UI_LBL_PROD_STAT    ui_Label15
// #define UI_LBL_PROD_PERCENT ui_Label44
// #define UI_ARC_AVAILABILITY ui_Arc3
// #define UI_ARC_PERFORMANCE  ui_Arc9
// #define UI_ARC_QUALITY      ui_Arc10
// #define UI_LBL_AVAILABILITY ui_Label46
// #define UI_LBL_PERFORMANCE  ui_Label47
// #define UI_LBL_QUALITY      ui_Label48

// #define UI_LBL_WO           ui_Label55
// #define UI_LBL_SKU          ui_Label57
// #define UI_LBL_BATCH        ui_Label56
// #define UI_LBL_LINE         ui_Label58

// #define UI_LBL_SPEED_PARAM  ui_Label64
// #define UI_LBL_TIME_ETC     ui_Label65
// #define UI_LBL_RUNDOWN_TIME ui_Label67

// #define UI_TA_TARGET        ui_TextArea2
// #define UI_KEYBOARD_TARGET  ui_Keyboard2
// #define UI_LBL_TARGET       ui_Label73
// #define UI_LBL_TOTAL_OUT    ui_Label74
// #define UI_LBL_GOOD_QTY     ui_Label75
// #define UI_LBL_DEFECT_QTY   ui_Label76
// #define UI_LBL_BALANCE      ui_Label77

// // ==============================================================================
// // 4. INISIALISASI HARDWARE DISPLAY & TOUCH PANEL
// // ==============================================================================
// #define TFT_BL 2
// Arduino_ESP32RGBPanel *bus = new Arduino_ESP32RGBPanel(
//     40, 41, 39, 42,
//     45, 48, 47, 21, 14,
//     5, 6, 7, 15, 16, 4,
//     8, 3, 46, 9, 1,
//     0, 8, 4, 43, 0, 8, 4, 12, 1, 16000000, false, 0, 0
// );
// Arduino_RGB_Display *gfx = new Arduino_RGB_Display(800, 480, bus);

// #define TOUCH_SDA     19
// #define TOUCH_SCL     20
// #define TOUCH_INT     -1
// #define TOUCH_RST     38

// // WAJIB 800x800 agar raw_y (795) tidak terpotong (clipped) oleh library!
// TAMC_GT911 tp = TAMC_GT911(TOUCH_SDA, TOUCH_SCL, TOUCH_INT, TOUCH_RST, 800, 800);

// // ==============================================================================
// // 5. BUFFER & DRIVER LVGL v9
// // ==============================================================================
// #define SCREEN_WIDTH  800
// #define SCREEN_HEIGHT 480
// #define DRAW_BUF_SIZE (SCREEN_WIDTH * SCREEN_HEIGHT / 10 * 2)
// static uint8_t draw_buf[DRAW_BUF_SIZE];

// void my_disp_flush(lv_display_t *display, const lv_area_t *area, uint8_t * px_map) {
//   uint32_t w = (area->x2 - area->x1 + 1);
//   uint32_t h = (area->y2 - area->y1 + 1);
//   gfx->draw16bitRGBBitmap(area->x1, area->y1, (uint16_t *)px_map, w, h);
//   lv_display_flush_ready(display);
// }

// // -------------------------------------------------------------
// // FUNGSI BACA TOUCH (KALIBRASI MATEMATIS ABSOLUT)
// // -------------------------------------------------------------
// void my_touchpad_read(lv_indev_t * indev, lv_indev_data_t * data) {
//   tp.read();
//   if (tp.isTouched && tp.touches > 0) {
//     data->state = LV_INDEV_STATE_PRESSED;

//     int raw_x = tp.points[0].x;
//     int raw_y = tp.points[0].y;

//     // RUMUS FIX BERDASARKAN ANGKA ASLI DARI LAYAR ANDA:
//     // Sumbu X: Kiri (800) ke Kanan (320) dipetakan ke layar 0 - 800
//     int cx = map(raw_x, 800, 320, 0, 800);
    
//     // Sumbu Y: Atas (800) ke Bawah (520) dipetakan ke layar 0 - 480
//     int cy = map(raw_y, 800, 520, 0, 480);

//     // Kunci nilai agar pas di layar
//     data->point.x = constrain(cx, 0, 799);
//     data->point.y = constrain(cy, 0, 479);

//   } else {
//     data->state = LV_INDEV_STATE_RELEASED;
//   }
// }

// uint32_t my_tick_get_cb(void) { 
//   return millis(); 
// }

// // ==============================================================================
// // 6. LOGIKA MAESTRO (MAINTENANCE & PRODUCTION)
// // ==============================================================================
// bool read_number(JsonDocument& doc, const char* key, float& result) {
//     JsonVariantConst value = doc[key];
//     if (value.isNull() ||
//         (!value.is<int>() && !value.is<long>() &&
//          !value.is<float>() && !value.is<double>())) {
//         return false;
//     }

//     const double number = value.as<double>();
//     if (!isfinite(number) || number > FLT_MAX || number < -FLT_MAX) {
//         return false;
//     }
//     result = static_cast<float>(number);
//     return isfinite(result);
// }

// const char* read_text(JsonDocument& doc, const char* key) {
//     JsonVariantConst value = doc[key];
//     if (value.isNull() || !value.is<const char*>()) {
//         return "N/A";
//     }
//     const char* text = value.as<const char*>();
//     return (text != nullptr && text[0] != '\0') ? text : "N/A";
// }

// void set_label_text(lv_obj_t* label, const char* text) {
//     if (label != nullptr) {
//         lv_label_set_text(label, text);
//     }
// }

// void set_sensor_gauge(
//     JsonDocument& doc,
//     bool sensor_fresh,
//     const char* key,
//     lv_obj_t* arc,
//     lv_obj_t* label,
//     const char* unit,
//     float arc_scale,
//     int decimals
// ) {
//     float value = 0.0f;
//     if (!sensor_fresh || !read_number(doc, key, value)) {
//         if (arc != nullptr) {
//             lv_obj_add_flag(arc, LV_OBJ_FLAG_HIDDEN);
//         }
//         set_label_text(label, "N/A");
//         return;
//     }

//     const float arc_value = value * arc_scale;
//     if (!isfinite(arc_value) || arc_value > INT_MAX || arc_value < INT_MIN) {
//         if (arc != nullptr) {
//             lv_obj_add_flag(arc, LV_OBJ_FLAG_HIDDEN);
//         }
//         set_label_text(label, "N/A");
//         return;
//     }

//     if (arc != nullptr) {
//         lv_obj_remove_flag(arc, LV_OBJ_FLAG_HIDDEN);
//         lv_arc_set_value(arc, static_cast<int>(lroundf(arc_value)));
//     }

//     char text[40];
//     if (decimals == 0) {
//         snprintf(text, sizeof(text), "%.0f %s", value, unit);
//     } else if (decimals == 1) {
//         snprintf(text, sizeof(text), "%.1f %s", value, unit);
//     } else if (decimals == 2) {
//         snprintf(text, sizeof(text), "%.2f %s", value, unit);
//     } else {
//         snprintf(text, sizeof(text), "%.3f %s", value, unit);
//     }
//     set_label_text(label, text);
// }

// void set_percent_gauge(
//     JsonDocument& doc,
//     const char* key,
//     lv_obj_t* arc,
//     lv_obj_t* label
// ) {
//     float value = 0.0f;
//     if (!read_number(doc, key, value) || value < 0.0f || value > 100.0f) {
//         if (arc != nullptr) {
//             lv_obj_add_flag(arc, LV_OBJ_FLAG_HIDDEN);
//         }
//         set_label_text(label, "N/A");
//         return;
//     }

//     if (arc != nullptr) {
//         lv_obj_remove_flag(arc, LV_OBJ_FLAG_HIDDEN);
//         lv_arc_set_value(arc, static_cast<int>(lroundf(value)));
//     }
//     if (label != nullptr) {
//         lv_label_set_text_fmt(label, "%.0f%%", value);
//     }
// }

// void set_quantity_label(
//     JsonDocument& doc,
//     const char* key,
//     lv_obj_t* label,
//     const char* description
// ) {
//     float value = 0.0f;
//     if (read_number(doc, key, value) && value >= 0.0f &&
//         floorf(value) == value) {
//         lv_label_set_text_fmt(label, "%s: %.0f pcs", description, value);
//     } else {
//         lv_label_set_text_fmt(label, "%s: N/A", description);
//     }
// }

// void process_maestro_data(JsonDocument& doc) {
//     const bool sensor_fresh =
//         doc["sensor_stale"].is<bool>() && !doc["sensor_stale"].as<bool>();

//     set_sensor_gauge(
//         doc, sensor_fresh, "suhu", UI_ARC_SUHU, ui_Label2, "C", 1.0f, 1
//     );
//     set_sensor_gauge(
//         doc, sensor_fresh, "getaran", UI_ARC_GETARAN, ui_Label40, "m/s2",
//         1.0f, 3
//     );
//     set_sensor_gauge(
//         doc, sensor_fresh, "arus", UI_ARC_ARUS, ui_Label5, "A", 100.0f, 2
//     );
//     set_sensor_gauge(
//         doc, sensor_fresh, "rpm", UI_ARC_RPM, ui_Label43, "RPM", 1.0f, 0
//     );

//     const char* actual_machine = read_text(doc, "actual_machine_state");
//     const char* controller_status = read_text(doc, "controller_status");
//     float commanded_pwm = 0.0f;
//     const bool has_commanded_pwm =
//         read_number(doc, "commanded_pwm", commanded_pwm);
//     if (strcmp(actual_machine, "N/A") == 0) {
//         if (has_commanded_pwm) {
//             lv_label_set_text_fmt(
//                 UI_LBL_MACH_STAT,
//                 "Machine: N/A\nCmd: %s PWM %.0f",
//                 controller_status,
//                 commanded_pwm
//             );
//         } else {
//             set_label_text(UI_LBL_MACH_STAT, "Machine: N/A\nCmd: N/A");
//         }
//     } else {
//         lv_label_set_text_fmt(
//             UI_LBL_MACH_STAT,
//             "Machine: %s\nCmd: %s",
//             actual_machine,
//             controller_status
//         );
//     }
//     lv_obj_add_flag(UI_ARC_MACH_STAT, LV_OBJ_FLAG_HIDDEN);
//     set_label_text(UI_LBL_MACH_PERCENT, "N/A");

//     const char* production_status = read_text(doc, "production_status");
//     lv_label_set_text_fmt(
//         UI_LBL_PROD_STAT,
//         "Production:\n%s",
//         production_status
//     );
//     lv_obj_add_flag(UI_ARC_PROD_STAT, LV_OBJ_FLAG_HIDDEN);
//     set_label_text(UI_LBL_PROD_PERCENT, "N/A");

//     set_percent_gauge(
//         doc, "availability_pct", UI_ARC_AVAILABILITY, UI_LBL_AVAILABILITY
//     );
//     set_percent_gauge(
//         doc, "performance_pct", UI_ARC_PERFORMANCE, UI_LBL_PERFORMANCE
//     );
//     set_percent_gauge(doc, "quality_pct", UI_ARC_QUALITY, UI_LBL_QUALITY);

//     const char* wo = read_text(doc, "wo");
//     const char* sku = read_text(doc, "sku");
//     const char* batch = read_text(doc, "batch");
//     const char* line = read_text(doc, "line");
//     const char* operator_name = read_text(doc, "operator");
//     lv_label_set_text_fmt(UI_LBL_WO, "WO: %s", wo);
//     lv_label_set_text_fmt(UI_LBL_SKU, "Product ID: %s", sku);
//     lv_label_set_text_fmt(UI_LBL_BATCH, "Batch: %s", batch);
//     lv_label_set_text_fmt(UI_LBL_LINE, "Line ID: %s", line);
//     lv_label_set_text_fmt(ui_Label59, "Operator: %s", operator_name);

//     float actual_speed = 0.0f;
//     float standard_speed = 0.0f;
//     const bool has_actual_speed =
//         read_number(doc, "actual_speed", actual_speed);
//     const bool has_standard_speed =
//         read_number(doc, "std_speed", standard_speed);
//     if (has_actual_speed && has_standard_speed) {
//         lv_label_set_text_fmt(
//             UI_LBL_SPEED_PARAM,
//             "Gross avg: %.2f | Standard: %.2f pcs/min",
//             actual_speed,
//             standard_speed
//         );
//     } else if (has_actual_speed) {
//         lv_label_set_text_fmt(
//             UI_LBL_SPEED_PARAM,
//             "Gross avg: %.2f pcs/min | Standard: N/A",
//             actual_speed
//         );
//     } else {
//         set_label_text(UI_LBL_SPEED_PARAM, "Gross avg/standard: N/A");
//     }
//     lv_label_set_text_fmt(
//         UI_LBL_TIME_ETC,
//         "Start & ETC: %s",
//         read_text(doc, "start_etc")
//     );

//     float runtime = 0.0f;
//     float downtime = 0.0f;
//     const bool has_runtime = read_number(doc, "run_time", runtime);
//     const bool has_downtime = read_number(doc, "downtime", downtime);
//     if (has_runtime && has_downtime) {
//         lv_label_set_text_fmt(
//             UI_LBL_RUNDOWN_TIME,
//             "Run: %.0f min | Downtime: %.0f min",
//             runtime,
//             downtime
//         );
//     } else {
//         set_label_text(UI_LBL_RUNDOWN_TIME, "Run/Downtime: N/A");
//     }

//     set_quantity_label(
//         doc, "target_qty", UI_LBL_TARGET, "Target Quantity"
//     );
//     set_quantity_label(
//         doc, "total_output", UI_LBL_TOTAL_OUT, "Total Output"
//     );
//     set_quantity_label(
//         doc, "good_qty", UI_LBL_GOOD_QTY, "Good Quantity"
//     );
//     set_quantity_label(
//         doc, "defect_qty", UI_LBL_DEFECT_QTY, "Defect Quantity"
//     );
//     set_quantity_label(
//         doc, "remaining_qty", UI_LBL_BALANCE, "Balance / Remaining"
//     );

//     set_label_text(
//         ui_Label6,
//         sensor_fresh ? "Sensor: LIVE" : "Sensor: STALE / N/A"
//     );
//     set_label_text(
//         ui_Label39,
//         sensor_fresh ? "Sensor: LIVE" : "Sensor: STALE / N/A"
//     );
// }

// // ==============================================================================
// // 7. KONEKSI & CALLBACK MQTT
// // ==============================================================================
// void setup_wifi() {
//   Serial.print("Connecting to Wi-Fi: ");
//   Serial.println(ssid);
//   WiFi.begin(ssid, password);
//   int attempts = 0;
//   while (WiFi.status() != WL_CONNECTED && attempts < 20) {
//     delay(500);
//     attempts++;
//     Serial.print(".");
//   }
//   Serial.println();

//   if (WiFi.status() == WL_CONNECTED) {
//     Serial.print("Wi-Fi connected; IP: ");
//     Serial.println(WiFi.localIP());
//   } else {
//     Serial.print("Wi-Fi connection failed; status=");
//     Serial.println(static_cast<int>(WiFi.status()));
//   }
// }

// boolean reconnect() {
//   Serial.print("Connecting to MQTT ");
//   Serial.print(mqtt_server);
//   Serial.print(":");
//   Serial.print(mqtt_port);
//   Serial.println("...");
//   if (client.connect("MAESTRO-ESP32-S3")) {
//     if (client.subscribe(mqtt_topic, 0)) {
//       Serial.print("Subscribed read-only to ");
//       Serial.println(mqtt_topic);
//       return true;
//     }
//     Serial.println("MQTT subscription failed for display topic.");
//     client.disconnect();
//   } else {
//     Serial.print("MQTT connection failed; state=");
//     Serial.println(client.state());
//   }
//   return false;
// }

// void mqtt_callback(char* topic, byte* payload, unsigned int length) {
//   if (strcmp(topic, mqtt_topic) != 0) {
//     return;
//   }

//   StaticJsonDocument<1024> doc;
//   DeserializationError error = deserializeJson(doc, payload, length);

//   if (error) {
//     Serial.print("Invalid display MQTT JSON: ");
//     Serial.println(error.c_str());
//     return;
//   }
//   if (!doc.is<JsonObject>()) {
//     Serial.println("Ignored display MQTT payload: expected a JSON object.");
//     return;
//   }
//   if (!doc["schema_version"].is<int>() ||
//       doc["schema_version"].as<int>() != 1) {
//     Serial.println("Ignored display MQTT payload: unsupported schema version.");
//     return;
//   }

//   process_maestro_data(doc);
//   Serial.print("Display snapshot received from ");
//   Serial.println(topic);
// }

// // ==============================================================================
// // 8. SETUP & LOOP UTAMA
// // ==============================================================================
// void setup() {
//   Serial.begin(115200);
//   delay(500);
//   Serial.println();
//   Serial.println("MAESTRO ESP32-S3 display starting");

//   // Inisialisasi Layar
//   Serial.println("Initializing display...");
//   gfx->begin();
//   gfx->fillScreen(0x0000);
//   pinMode(TFT_BL, OUTPUT);
//   digitalWrite(TFT_BL, HIGH);

//   // Inisialisasi I2C & Touch GT911
//   Serial.println("Initializing touch controller...");
//   Wire.begin(TOUCH_SDA, TOUCH_SCL);
//   Wire.setClock(400000);
  
//   tp.begin();
//   tp.setRotation(ROTATION_NORMAL); 

//   // Inisialisasi LVGL v9
//   lv_init();
//   lv_tick_set_cb(my_tick_get_cb);

//   lv_display_t *disp = lv_display_create(SCREEN_WIDTH, SCREEN_HEIGHT);
//   lv_display_set_flush_cb(disp, my_disp_flush);
//   lv_display_set_buffers(disp, draw_buf, NULL, DRAW_BUF_SIZE, LV_DISPLAY_RENDER_MODE_PARTIAL);

//   lv_indev_t *indev = lv_indev_create();
//   lv_indev_set_type(indev, LV_INDEV_TYPE_POINTER);
//   lv_indev_set_read_cb(indev, my_touchpad_read);
//   lv_indev_set_display(indev, disp);

//   // Kursor Visual Titik Merah
//   if (SHOW_CURSOR) {
//     lv_obj_t * cursor_obj = lv_obj_create(lv_layer_top());
//     lv_obj_set_size(cursor_obj, 14, 14);
//     lv_obj_set_style_radius(cursor_obj, LV_RADIUS_CIRCLE, 0);
//     lv_obj_set_style_bg_color(cursor_obj, lv_palette_main(LV_PALETTE_RED), 0);
//     lv_obj_set_style_border_color(cursor_obj, lv_color_white(), 0);
//     lv_obj_set_style_border_width(cursor_obj, 2, 0);
//     lv_indev_set_cursor(indev, cursor_obj);
//   }

//   // Inisialisasi UI SquareLine
//   Serial.println("Initializing SquareLine UI...");
//   ui_init(); 
//   StaticJsonDocument<1> empty_snapshot;
//   process_maestro_data(empty_snapshot);

//   // Target is sourced from the MES work order in this read-only phase.
//   lv_obj_add_flag(UI_TA_TARGET, LV_OBJ_FLAG_HIDDEN);
//   lv_obj_add_flag(UI_KEYBOARD_TARGET, LV_OBJ_FLAG_HIDDEN);

//   // Setup WiFi & MQTT
//   Serial.println("Initializing Wi-Fi and MQTT...");
//   setup_wifi();
//   if (client.setBufferSize(2048)) {
//     Serial.println("MQTT packet buffer set to 2048 bytes.");
//   } else {
//     Serial.println("ERROR: Could not increase MQTT packet buffer.");
//   }
//   client.setServer(mqtt_server, mqtt_port);
//   client.setCallback(mqtt_callback); 
//   Serial.println("Display startup complete.");
// }

// void loop() {
//   if (WiFi.status() == WL_CONNECTED) {
//     if (!client.connected()) {
//       unsigned long now = millis();
//       if (now - lastReconnectAttempt > 5000) {
//         lastReconnectAttempt = now;
//         if (reconnect()) lastReconnectAttempt = 0;
//       }
//     } else {
//       client.loop(); 
//     }
//   } else {
//     static unsigned long last_wifi_warning = 0;
//     const unsigned long now = millis();
//     if (now - last_wifi_warning >= 5000) {
//       last_wifi_warning = now;
//       Serial.print("Wi-Fi disconnected; status=");
//       Serial.println(static_cast<int>(WiFi.status()));
//     }
//   }
  
//   lv_timer_handler(); 
//   delay(5);
// }