import { webview } from '@kit.ArkWeb';
import { photoAccessHelper } from '@kit.MediaLibraryKit';
import { fileIo } from '@kit.CoreFileKit';
import { util } from '@kit.ArkTS';
import { promptAction } from '@kit.ArkUI';
import { SERVER_URL } from '../common/Config';
import { RecordsPage } from './RecordsPage';

/**
 * 医询 AI · 鸿蒙端
 * ------------------------------------------------------------
 * 混合架构（Hybrid）：
 *   Tab1 智能诊疗 —— ArkWeb 加载后端页面，负责全部业务界面
 *   Tab2 诊断记录 —— 纯 ArkUI + HTTP Kit 原生渲染，不走 WebView
 *   悬浮按钮    —— 调 HarmonyOS 系统相册选片，base64 注入网页
 *
 * 用到的鸿蒙能力：
 *   ArkWeb / ArkUI / Tabs / List / HTTP Kit / MediaLibrary Kit / CoreFileKit / Base64
 */
@Entry
@Component
struct Index {
  controller: webview.WebviewController = new webview.WebviewController();
  @State curTab: number = 0;
  @State progress: number = 0;
  @State failed: boolean = false;
  @State picking: boolean = false;

  /** 调系统相册选一张 X 光片 → 读文件 → base64 → 注入网页 */
  async pickPhoto(): Promise<void> {
    if (this.picking) {
      return;
    }
    this.picking = true;
    try {
      const picker = new photoAccessHelper.PhotoViewPicker();
      const result = await picker.select({
        MIMEType: photoAccessHelper.PhotoViewMIMETypes.IMAGE_TYPE,
        maxSelectNumber: 1
      });
      if (!result.photoUris || result.photoUris.length === 0) {
        return;
      }
      const uri: string = result.photoUris[0];
      const file = fileIo.openSync(uri, fileIo.OpenMode.READ_ONLY);
      const size: number = fileIo.statSync(file.fd).size;
      const buffer = new ArrayBuffer(size);
      fileIo.readSync(file.fd, buffer);
      fileIo.closeSync(file);

      const b64: string = new util.Base64Helper().encodeToStringSync(new Uint8Array(buffer));
      const dataUrl: string = 'data:image/jpeg;base64,' + b64;

      // 注入网页：让前端把它当作刚上传的图片
      await this.controller.runJavaScript(`window.setImageFromNative('${dataUrl}')`);
      this.curTab = 0;
      promptAction.showToast({ message: '影像已载入，点「开始 AI 诊断」', duration: 2200 });
    } catch (e) {
      promptAction.showToast({ message: '选图失败，请重试', duration: 2000 });
    } finally {
      this.picking = false;
    }
  }

  @Builder
  tabBar(title: string, icon: string, index: number) {
    Column() {
      Text(icon).fontSize(19).opacity(this.curTab === index ? 1 : 0.55)
      Text(title)
        .fontSize(10.5)
        .margin({ top: 2 })
        .fontColor(this.curTab === index ? '#0f766e' : '#94a3b8')
        .fontWeight(this.curTab === index ? FontWeight.Bold : FontWeight.Normal)
    }
    .width('100%')
    .height('100%')
    .justifyContent(FlexAlign.Center)
  }

  build() {
    Tabs({ barPosition: BarPosition.End, index: this.curTab }) {
      // ---------------- 智能诊疗（ArkWeb） ----------------
      TabContent() {
        Stack({ alignContent: Alignment.BottomEnd }) {
          Column() {
            // 加载进度条
            if (this.progress < 100 && !this.failed) {
              Progress({ value: this.progress, total: 100, type: ProgressType.Linear })
                .width('100%')
                .height(2)
                .color('#14b8a6')
                .backgroundColor('#e2e8f0')
            }

            Stack() {
              Web({ src: SERVER_URL, controller: this.controller })
                .javaScriptAccess(true)
                .domStorageAccess(true)
                .fileAccess(true)
                .imageAccess(true)
                .zoomAccess(false)
                .width('100%')
                .height('100%')
                .onProgressChange((event) => {
                  this.progress = event.newProgress;
                })
                .onPageEnd(() => {
                  this.failed = false;
                })
                .onErrorReceive(() => {
                  this.failed = true;
                })

              if (this.failed) {
                Column() {
                  Text('无法连接后端服务').fontSize(17).fontWeight(FontWeight.Bold).fontColor('#0f172a')
                  Text(SERVER_URL).fontSize(11).fontColor('#64748b').margin({ top: 8 })
                  Text('请确认电脑已运行 server.py，且手机与电脑在同一 WiFi')
                    .fontSize(12)
                    .fontColor('#94a3b8')
                    .margin({ top: 6 })
                    .textAlign(TextAlign.Center)
                    .padding({ left: 30, right: 30 })
                  Button('重新加载')
                    .margin({ top: 18 })
                    .backgroundColor('#0f766e')
                    .onClick(() => {
                      this.failed = false;
                      this.controller.loadUrl(SERVER_URL);
                    })
                }
                .width('100%')
                .height('100%')
                .justifyContent(FlexAlign.Center)
                .backgroundColor('#f8fafc')
              }
            }
            .layoutWeight(1)
            .width('100%')
          }
          .width('100%')
          .height('100%')

          // 悬浮：系统相册选片
          Button() {
            Column() {
              Text('📷').fontSize(21)
              Text('相册').fontSize(9.5).fontColor('#ffffff').margin({ top: 1 })
            }
          }
          .width(58)
          .height(58)
          .borderRadius(29)
          .backgroundColor('#0f766e')
          .shadow({ radius: 14, color: '#330f766e', offsetY: 5 })
          .margin({ right: 16, bottom: 18 })
          .onClick(() => { this.pickPhoto(); })
        }
      }
      .tabBar(this.tabBar('智能诊疗', '🩺', 0))

      // ---------------- 诊断记录（原生 ArkUI） ----------------
      TabContent() {
        RecordsPage()
      }
      .tabBar(this.tabBar('诊断记录', '📋', 1))
    }
    .barHeight(56)
    .barBackgroundColor('#ffffff')
    .scrollable(false)
    .onChange((index: number) => {
      this.curTab = index;
    })
    .width('100%')
    .height('100%')
  }
}
