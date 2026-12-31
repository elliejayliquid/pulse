#!/usr/bin/env bash
# Install an APK in a fresh emulator, open it, and take screenshots.
# For GitHub's Linux runners: try-android.sh <apk> <package>
set -euo pipefail
apk=$1 package=$2
bin="$ANDROID_HOME/cmdline-tools/latest/bin"
image="system-images;android-35;google_apis;x86_64"
export PATH="$ANDROID_HOME/platform-tools:$ANDROID_HOME/emulator:$PATH"
export ANDROID_AVD_HOME="$HOME/.android/avd"
mkdir -p screens "$ANDROID_AVD_HOME"

echo 'KERNEL=="kvm", GROUP="kvm", MODE="0666", OPTIONS+="static_node=kvm"' | sudo tee /etc/udev/rules.d/99-kvm.rules >/dev/null
sudo udevadm control --reload-rules
sudo udevadm trigger --name-match=kvm

(yes || true) | "$bin/sdkmanager" --install emulator platform-tools "$image" >/dev/null
echo no | "$bin/avdmanager" create avd --name test --package "$image" --device pixel_6 --force
emulator -avd test -no-window -no-audio -no-boot-anim -no-snapshot -gpu swiftshader_indirect >screens/emulator.txt 2>&1 &
timeout 300 adb wait-for-device shell 'while [ "$(getprop sys.boot_completed)" != 1 ]; do sleep 2; done'
adb shell settings put secure show_ime_with_hard_keyboard 1
adb shell input keyevent 82

shot() { adb exec-out screencap -p >"screens/$1.png"; }
adb install "$apk"
adb logcat -c
adb shell monkey -p "$package" -c android.intent.category.LAUNCHER 1 >/dev/null
sleep 20
shot 1-open
adb shell input tap 400 2050 # the writing box
sleep 4
adb shell input text 'hello%sfrom%sthe%semulator'
sleep 3
shot 2-typing
adb shell input keyevent 4 # closes the keyboard
sleep 2
shot 3-after
adb logcat -d >screens/logcat.txt
if ! adb shell pidof "$package"; then
  echo "The app isn't running any more"
  grep -A20 'FATAL EXCEPTION' screens/logcat.txt || true
  exit 1
fi
adb emu kill
