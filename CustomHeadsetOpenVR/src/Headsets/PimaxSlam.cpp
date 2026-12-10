#include "PimaxSlam.h"

#ifdef PVR_EXISTS

#include "../Helpers/EyeTrackingOutput.h"
#include "../Helpers/PimaxCamera.h"
#include "../Helpers/PimaxHandTracking.h"
#include "../Helpers/MiscHelper.h"
#include "../Helpers/vr_blockqueue.h"

#include <DirectXMath.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include "nlohmann/json.hpp"
#include <PVR_Math.h>
#include <shared_mutex>

// Matches driver_aapvr.
static constexpr uint64_t k_UniverseId = 30;

// Produces smooth device-local angular velocity (rad/s) for SteamVR pose
// prediction and keeps quaternion sign continuous across PVR's q / -q
// double-cover flips.
//
// SteamVR predicts vr::DriverPose_t::qRotation using vecAngularVelocity in the
// device's local frame (q * exp(0.5 * dt * w)). Pimax PVR's reported
// AngularVelocity is smooth gyro-derived angular velocity in head-local space,
// EXCEPT its XZ components are rotated around Y by a constant tracking-origin /
// recenter yaw offset R_y(theta) (which rotates pitch into roll or inverted
// pitch while leaving Y/yaw exact). Differentiating PVR's orientation directly
// fixes the axes, but PVR's orientation timestamps have ~0.4 ms jitter that
// turns into visible velocity spikes during fast turns.
//
// Instead, we calibrate the constant XZ rotation R_y(theta) online against a
// time-aligned (~8 ms) orientation derivative, then rotate PVR's smooth gyro
// vector by R_y(theta). Before lock (first ~30 ms of pitch/roll motion or
// briefly after a recenter), XZ smoothly falls back to an EMA-filtered
// orientation derivative while Y uses PVR's exact yaw gyro immediately.
class LocalAngularVelocityEstimator {
public:
	void Reset() {
		ResetHistory();
		ResetCalibration();
	}

	void ResetHistory() {
		count = 0;
		head = 0;
		haveSmoothedDiff = false;
		smoothedDiff = {0.0, 0.0, 0.0};
		lastVelocity = {0.0, 0.0, 0.0};
		havePrevGyroY = false;
		havePrevGyroXZ = false;
		gyroDerivEma = {0.0, 0.0, 0.0};
	}

	void ResetCalibration() {
		calCosSum = 0.0;
		calSinSum = 0.0;
		calWeight = 0.0;
		calMismatchCount = 0;
		gyroBlend = 0.0;
		yAxisTrusted = true;
		yMismatchCount = 0;
		havePrevGyroXZ = false;
		gyroDerivEma[0] = 0.0;
		gyroDerivEma[2] = 0.0;
	}

	void Update(double timeSeconds, vr::HmdQuaternion_t& q, const pvrVector3f& pvrAngularVelocity, double outVelocity[3]) {
		const double norm = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
		if (!(norm > 1e-9) || !std::isfinite(norm) || !std::isfinite(timeSeconds)) {
			Reset();
			outVelocity[0] = outVelocity[1] = outVelocity[2] = 0.0;
			return;
		}
		q.x /= norm;
		q.y /= norm;
		q.z /= norm;
		q.w /= norm;

		double dtLatest = 0.002;
		if (count > 0) {
			const Sample& latest = samples[head];
			// Keep quaternion sign continuous across PVR q / -q flips.
			const double dot = latest.q.x * q.x + latest.q.y * q.y + latest.q.z * q.z + latest.q.w * q.w;
			if (dot < 0.0) {
				q.x = -q.x;
				q.y = -q.y;
				q.z = -q.z;
				q.w = -q.w;
			}
			dtLatest = timeSeconds - latest.t;
			if (dtLatest < -0.1 || dtLatest > 0.1) {
				ResetHistory();
				dtLatest = 0.002;
			} else if (dtLatest <= 1e-6) {
				outVelocity[0] = lastVelocity[0];
				outVelocity[1] = lastVelocity[1];
				outVelocity[2] = lastVelocity[2];
				return;
			}
		}

		// Pick the newest buffered sample at least kTargetWindowSeconds old
		// (~8 ms = 4 ticks at 500 Hz). Centered at t - 4 ms, this matches the
		// ~4 ms group delay of PVR's AngularVelocity for accurate calibration.
		const Sample* ref = nullptr;
		if (count > 0) {
			for (size_t i = 0; i < count; ++i) {
				const size_t idx = (head + kCapacity - i) % kCapacity;
				const double dt = timeSeconds - samples[idx].t;
				if (dt > 0.1) {
					break;
				}
				ref = &samples[idx];
				if (dt >= kTargetWindowSeconds) {
					break;
				}
			}
		}

		double wx = 0.0, wy = 0.0, wz = 0.0;
		bool haveDiff = false;
		bool haveCalWindow = false;
		bool discontinuous = false;
		if (ref) {
			const double dt = timeSeconds - ref->t;
			if (dt > 1e-4) {
				// Local relative rotation: dq = conj(ref->q) * q.
				double dx = ref->q.w * q.x - ref->q.x * q.w - ref->q.y * q.z + ref->q.z * q.y;
				double dy = ref->q.w * q.y + ref->q.x * q.z - ref->q.y * q.w - ref->q.z * q.x;
				double dz = ref->q.w * q.z - ref->q.x * q.y + ref->q.y * q.x - ref->q.z * q.w;
				double dw = ref->q.w * q.w + ref->q.x * q.x + ref->q.y * q.y + ref->q.z * q.z;
				if (dw < 0.0) {
					dx = -dx;
					dy = -dy;
					dz = -dz;
					dw = -dw;
				}
				const double sinHalf = std::sqrt(dx * dx + dy * dy + dz * dz);
				const double angle = sinHalf > 1e-9 ? 2.0 * std::atan2(sinHalf, dw) : 2.0 * sinHalf;
				const double omegaMag = angle / dt;
				if (omegaMag > kMaxPlausibleAngularSpeed) {
					discontinuous = true;
				} else {
					const double scale = sinHalf > 1e-9 ? (omegaMag / sinHalf) : (2.0 / dt);
					wx = dx * scale;
					wy = dy * scale;
					wz = dz * scale;
					haveDiff = true;
					haveCalWindow = (dt >= kMinCalWindowSeconds && dt <= 0.04);
				}
			}
		}

		if (discontinuous) {
			ResetHistory();
			ResetCalibration();
		}

		if (count == 0) {
			head = 0;
			count = 1;
		} else {
			head = (head + 1) % kCapacity;
			if (count < kCapacity) {
				++count;
			}
		}
		samples[head] = {timeSeconds, q};

		if (haveDiff) {
			if (!haveSmoothedDiff) {
				smoothedDiff = {wx, wy, wz};
				haveSmoothedDiff = true;
			} else {
				const double alpha = 1.0 - std::exp(-dtLatest / kFallbackEmaTauSeconds);
				smoothedDiff[0] += alpha * (wx - smoothedDiff[0]);
				smoothedDiff[1] += alpha * (wy - smoothedDiff[1]);
				smoothedDiff[2] += alpha * (wz - smoothedDiff[2]);
			}
		}

		const double px = static_cast<double>(pvrAngularVelocity.x);
		const double py = static_cast<double>(pvrAngularVelocity.y);
		const double pz = static_cast<double>(pvrAngularVelocity.z);
		const double pMagSq = px * px + py * py + pz * pz;
		const bool pvrValid =
			std::isfinite(px) && std::isfinite(py) && std::isfinite(pz) &&
			pMagSq <= (kMaxPlausibleAngularSpeed * kMaxPlausibleAngularSpeed);

		// Verify Y-axis gyro sanity whenever yawing noticeably.
		if (haveCalWindow && pvrValid && std::fabs(wy) > 0.35) {
			const double yTol = (std::max)(0.5, 0.5 * std::fabs(wy));
			if (std::fabs(py - wy) > yTol) {
				if (++yMismatchCount >= 6) {
					yAxisTrusted = false;
				}
			} else {
				yMismatchCount = 0;
				yAxisTrusted = true;
			}
		}

		// Calibrate the constant XZ rotation R_y(theta) mapping PVR's smooth
		// gyro into true device-local angular velocity.
		if (haveCalWindow && pvrValid) {
			const double pXZ = std::sqrt(px * px + pz * pz);
			const double qXZ = std::sqrt(wx * wx + wz * wz);
			const double maxXZ = (std::max)(pXZ, qXZ);
			const double yDiff = std::fabs(py - wy);
			const double yAllow = (std::max)(0.45, 0.35 * (std::max)(std::fabs(py), std::fabs(wy)));

			if (pXZ >= kMinCalSpeed && qXZ >= kMinCalSpeed &&
				std::fabs(pXZ - qXZ) <= 0.35 * maxXZ &&
				yDiff <= yAllow) {
				const double dotXZ = px * wx + pz * wz;
				const double crossXZ = pz * wx - px * wz;
				const double denom = pXZ * qXZ;
				const double unitCos = dotXZ / denom;
				const double unitSin = crossXZ / denom;

				// Detect external recenter (sudden jump in theta).
				const double calMag = std::sqrt(calCosSum * calCosSum + calSinSum * calSinSum);
				if (calWeight >= kLockWeight && calMag > 1e-6) {
					const double curC = calCosSum / calMag;
					const double curS = calSinSum / calMag;
					const double cosErr = curC * unitCos + curS * unitSin;
					if (cosErr < 0.85) {
						if (++calMismatchCount >= 4) {
							ResetCalibration();
						}
					} else {
						calMismatchCount = 0;
					}
				}

				if (calMismatchCount == 0) {
					if (calWeight > kMaxCalWeight) {
						calCosSum *= kCalDecay;
						calSinSum *= kCalDecay;
						calWeight *= kCalDecay;
					}
					const double w = (std::min)(3.0, (std::min)(pXZ, qXZ));
					calCosSum += w * unitCos;
					calSinSum += w * unitSin;
					calWeight += w;
				}
			}
		}

		const double calMag = std::sqrt(calCosSum * calCosSum + calSinSum * calSinSum);
		const bool isLocked = pvrValid && yAxisTrusted && (calWeight >= kLockWeight) && (calMag >= 0.5 * calWeight);
		const double blendStep = (std::min)(1.0, (std::max)(0.0, dtLatest / kGyroBlendSeconds));
		if (isLocked) {
			gyroBlend = (std::min)(1.0, gyroBlend + blendStep);
		} else {
			gyroBlend = (std::max)(0.0, gyroBlend - blendStep);
		}

		double outX = haveSmoothedDiff ? smoothedDiff[0] : 0.0;
		double outY = (pvrValid && yAxisTrusted) ? py : (haveSmoothedDiff ? smoothedDiff[1] : 0.0);
		double outZ = haveSmoothedDiff ? smoothedDiff[2] : 0.0;

		// Compensate PVR's ~18-20 ms AngularVelocity low-pass lag on the smooth
		// gyro channels using an EMA-filtered derivative (clamped for safety).
		const double derivAlpha = 1.0 - std::exp(-dtLatest / kGyroLeadDerivTauSeconds);
		if (pvrValid && yAxisTrusted) {
			if (havePrevGyroY && dtLatest > 1e-4 && dtLatest < 0.05) {
				const double rawDy = (py - prevGyro[1]) / dtLatest;
				gyroDerivEma[1] += derivAlpha * (rawDy - gyroDerivEma[1]);
				gyroDerivEma[1] = (std::max)(-kMaxGyroAccel, (std::min)(kMaxGyroAccel, gyroDerivEma[1]));
			} else {
				gyroDerivEma[1] = 0.0;
			}
			prevGyro[1] = py;
			havePrevGyroY = true;
			outY = py + kGyroLeadSeconds * gyroDerivEma[1];
		} else {
			havePrevGyroY = false;
			gyroDerivEma[1] = 0.0;
		}

		if (pvrValid && calMag > 1e-6 && gyroBlend > 0.0) {
			const double c = calCosSum / calMag;
			const double s = calSinSum / calMag;
			double gyroX = c * px + s * pz;
			double gyroZ = -s * px + c * pz;
			if (isLocked && gyroBlend >= 0.99) {
				if (havePrevGyroXZ && dtLatest > 1e-4 && dtLatest < 0.05) {
					const double rawDx = (gyroX - prevGyro[0]) / dtLatest;
					const double rawDz = (gyroZ - prevGyro[2]) / dtLatest;
					gyroDerivEma[0] += derivAlpha * (rawDx - gyroDerivEma[0]);
					gyroDerivEma[2] += derivAlpha * (rawDz - gyroDerivEma[2]);
					gyroDerivEma[0] = (std::max)(-kMaxGyroAccel, (std::min)(kMaxGyroAccel, gyroDerivEma[0]));
					gyroDerivEma[2] = (std::max)(-kMaxGyroAccel, (std::min)(kMaxGyroAccel, gyroDerivEma[2]));
				} else {
					gyroDerivEma[0] = 0.0;
					gyroDerivEma[2] = 0.0;
				}
				prevGyro[0] = gyroX;
				prevGyro[2] = gyroZ;
				havePrevGyroXZ = true;
				gyroX += kGyroLeadSeconds * gyroDerivEma[0];
				gyroZ += kGyroLeadSeconds * gyroDerivEma[2];
			} else {
				havePrevGyroXZ = false;
				gyroDerivEma[0] = 0.0;
				gyroDerivEma[2] = 0.0;
			}
			if (!haveSmoothedDiff) {
				outX = gyroX;
				outZ = gyroZ;
			} else {
				outX += gyroBlend * (gyroX - outX);
				outZ += gyroBlend * (gyroZ - outZ);
			}
		} else {
			havePrevGyroXZ = false;
			gyroDerivEma[0] = 0.0;
			gyroDerivEma[2] = 0.0;
		}

		lastVelocity = {outX, outY, outZ};
		outVelocity[0] = outX;
		outVelocity[1] = outY;
		outVelocity[2] = outZ;
	}

	bool IsGyroCalibrated() const {
		const double calMag = std::sqrt(calCosSum * calCosSum + calSinSum * calSinSum);
		return (calWeight >= kLockWeight) && (calMag >= 0.5 * calWeight);
	}

	double CalibratedThetaRadians() const {
		return std::atan2(calSinSum, calCosSum);
	}

private:
	struct Sample {
		double t;
		vr::HmdQuaternion_t q;
	};

	static constexpr size_t kCapacity = 16;
	static constexpr double kTargetWindowSeconds = 0.008;
	static constexpr double kMinCalWindowSeconds = 0.005;
	static constexpr double kFallbackEmaTauSeconds = 0.006;
	static constexpr double kGyroBlendSeconds = 0.025;
	static constexpr double kGyroLeadSeconds = 0.018;
	static constexpr double kGyroLeadDerivTauSeconds = 0.015;
	static constexpr double kMaxGyroAccel = 150.0;
	static constexpr double kMaxPlausibleAngularSpeed = 40.0;
	static constexpr double kMinCalSpeed = 0.15;
	static constexpr double kLockWeight = 2.0;
	static constexpr double kMaxCalWeight = 40.0;
	static constexpr double kCalDecay = 0.99;

	std::array<Sample, kCapacity> samples = {};
	size_t count = 0;
	size_t head = 0;
	bool haveSmoothedDiff = false;
	std::array<double, 3> smoothedDiff = {0.0, 0.0, 0.0};
	std::array<double, 3> lastVelocity = {0.0, 0.0, 0.0};

	double calCosSum = 0.0;
	double calSinSum = 0.0;
	double calWeight = 0.0;
	int calMismatchCount = 0;
	double gyroBlend = 0.0;
	bool yAxisTrusted = true;
	int yMismatchCount = 0;
	bool havePrevGyroY = false;
	bool havePrevGyroXZ = false;
	std::array<double, 3> prevGyro = {0.0, 0.0, 0.0};
	std::array<double, 3> gyroDerivEma = {0.0, 0.0, 0.0};
};

// Derives smooth world-space linear velocity (m/s) from PVR positions.
// PVR's HeadPose.LinearVelocity over-scales sideways velocity (~1.8-2.2x)
// during yaw turns, causing SteamVR positional prediction to overshoot on
// nearby UI such as the SteamVR menu.
class LinearVelocityEstimator {
public:
	void Reset() {
		count = 0;
		head = 0;
		haveSmoothed = false;
		smoothed = {0.0, 0.0, 0.0};
		lastVelocity = {0.0, 0.0, 0.0};
	}

	void Update(double timeSeconds, const double position[3], double outVelocity[3]) {
		if (!std::isfinite(timeSeconds) ||
			!std::isfinite(position[0]) || !std::isfinite(position[1]) || !std::isfinite(position[2])) {
			Reset();
			outVelocity[0] = outVelocity[1] = outVelocity[2] = 0.0;
			return;
		}

		double dtLatest = 0.002;
		if (count > 0) {
			const Sample& latest = samples[head];
			dtLatest = timeSeconds - latest.t;
			if (dtLatest < -0.1 || dtLatest > 0.1) {
				Reset();
				dtLatest = 0.002;
			} else if (dtLatest <= 1e-6) {
				outVelocity[0] = lastVelocity[0];
				outVelocity[1] = lastVelocity[1];
				outVelocity[2] = lastVelocity[2];
				return;
			}
		}

		const Sample* ref = nullptr;
		if (count > 0) {
			for (size_t i = 0; i < count; ++i) {
				const size_t idx = (head + kCapacity - i) % kCapacity;
				const double dt = timeSeconds - samples[idx].t;
				if (dt > 0.1) {
					break;
				}
				ref = &samples[idx];
				if (dt >= kTargetWindowSeconds) {
					break;
				}
			}
		}

		double vx = 0.0, vy = 0.0, vz = 0.0;
		bool haveDiff = false;
		bool discontinuous = false;
		if (ref) {
			const double dt = timeSeconds - ref->t;
			if (dt > 1e-4) {
				vx = (position[0] - ref->p[0]) / dt;
				vy = (position[1] - ref->p[1]) / dt;
				vz = (position[2] - ref->p[2]) / dt;
				const double speedSq = vx * vx + vy * vy + vz * vz;
				if (speedSq > kMaxPlausibleLinearSpeed * kMaxPlausibleLinearSpeed) {
					discontinuous = true;
				} else {
					haveDiff = true;
				}
			}
		}

		if (discontinuous) {
			Reset();
		}

		if (count == 0) {
			head = 0;
			count = 1;
		} else {
			head = (head + 1) % kCapacity;
			if (count < kCapacity) {
				++count;
			}
		}
		samples[head] = {timeSeconds, {position[0], position[1], position[2]}};

		if (haveDiff) {
			if (!haveSmoothed) {
				smoothed = {vx, vy, vz};
				haveSmoothed = true;
			} else {
				const double alpha = 1.0 - std::exp(-dtLatest / kEmaTauSeconds);
				smoothed[0] += alpha * (vx - smoothed[0]);
				smoothed[1] += alpha * (vy - smoothed[1]);
				smoothed[2] += alpha * (vz - smoothed[2]);
			}
		}

		lastVelocity = haveSmoothed ? smoothed : std::array<double, 3>{0.0, 0.0, 0.0};
		outVelocity[0] = lastVelocity[0];
		outVelocity[1] = lastVelocity[1];
		outVelocity[2] = lastVelocity[2];
	}

private:
	struct Sample {
		double t;
		std::array<double, 3> p;
	};

	static constexpr size_t kCapacity = 16;
	static constexpr double kTargetWindowSeconds = 0.010;
	static constexpr double kEmaTauSeconds = 0.010;
	static constexpr double kMaxPlausibleLinearSpeed = 10.0;

	std::array<Sample, kCapacity> samples = {};
	size_t count = 0;
	size_t head = 0;
	bool haveSmoothed = false;
	std::array<double, 3> smoothed = {0.0, 0.0, 0.0};
	std::array<double, 3> lastVelocity = {0.0, 0.0, 0.0};
};

// A driver for Pimax Crystal controllers.
class PimaxCrystalControllerDriver : public vr::ITrackedDeviceServerDriver {
public:
	PimaxCrystalControllerDriver(vr::ETrackedControllerRole role) : role(role) {
	}

	vr::EVRInitError Activate(uint32_t unObjectId) override {
		deviceIndex = unObjectId;

		const bool isLeft = role == vr::TrackedControllerRole_LeftHand;

		const vr::PropertyContainerHandle_t container =
			vr::VRProperties()->TrackedDeviceToPropertyContainer(deviceIndex);

		vr::VRProperties()->SetInt32Property(container, vr::Prop_ControllerRoleHint_Int32, role);

		// Purely emulate an Oculus Touch controller for compatibility.
		vr::VRProperties()->SetStringProperty(container, vr::Prop_TrackingSystemName_String, "oculus");
		vr::VRProperties()->SetStringProperty(container, vr::Prop_ManufacturerName_String, "Oculus");
		vr::VRProperties()->SetStringProperty(
			container, vr::Prop_ModelNumber_String, isLeft ? "Oculus Quest2 (Left Controller)" : "Oculus Quest2 (Right Controller)");
		vr::VRProperties()->SetStringProperty(
			container, vr::Prop_InputProfilePath_String, "{oculus}/input/touch_profile.json");
		vr::VRProperties()->SetStringProperty(container, vr::Prop_ControllerType_String, "oculus_touch");
		if(k_UniverseId){
			vr::VRProperties()->SetUint64Property(container, vr::Prop_CurrentUniverseId_Uint64, k_UniverseId);
		}

		{
			using json = nlohmann::json;
			using namespace DirectX;

			std::filesystem::path renderModelPath = "{aapvr}/rendermodels/";
			std::string renderModel = isLeft ? "crystal_controller_left" : "crystal_controller_right";
			renderModelPath /= renderModel;

			vr::VRProperties()->SetStringProperty(
				container, vr::Prop_RenderModelName_String, renderModelPath.string().c_str());

			XMMATRIX originToGrip = XMMatrixIdentity();

			// SteamVR expects the pose at the origin of the render model.
			// Retrieve the tip transform from the rendermodel, and reverse it.
			const uint32_t length = vr::VRResources()->LoadSharedResource(
				(renderModelPath / (renderModel + ".json")).string().c_str(), nullptr, 0);
			std::string content;
			content.resize(length);
			vr::VRResources()->LoadSharedResource(
				(renderModelPath / (renderModel + ".json")).string().c_str(), content.data(), length);
			try {
				const auto modelJson = json::parse(content.cbegin(), content.cend(), nullptr, true, true);
				const auto componentLocal = modelJson["components"]["tip"]["component_local"];
				const auto orientation = componentLocal["rotate_xyz"].get<std::vector<float>>();
				const auto origin = componentLocal["origin"].get<std::vector<float>>();

				poseOffset = XMMatrixRotationRollPitchYaw(
					orientation[0] * 3.1415926f / 180,
					orientation[1] * 3.1415926f / 180,
					orientation[2] * 3.1415926f / 180);
				poseOffset.r[3] = XMVectorSet(origin[0], origin[1], origin[2], 1.f);
				poseOffset = XMMatrixInverse(nullptr, poseOffset);
			}
			catch (std::exception& exc) {
				DriverLog("Error parsing render model %s: %s", renderModel.c_str(), exc.what());
			}
		}

		// Setup the icons.
		vr::VRProperties()->SetStringProperty(
			container, vr::Prop_NamedIconPathDeviceOff_String, "{aapvr}/icons/crystal_controller_status_off.png");
		vr::VRProperties()->SetStringProperty(
			container, vr::Prop_NamedIconPathDeviceSearching_String, "{aapvr}/icons/crystal_controller_status_searching.gif");
		vr::VRProperties()->SetStringProperty(
			container, vr::Prop_NamedIconPathDeviceSearchingAlert_String, "{aapvr}/icons/crystal_controller_status_searching_alert.gif");
		vr::VRProperties()->SetStringProperty(
			container, vr::Prop_NamedIconPathDeviceReady_String, "{aapvr}/icons/crystal_controller_status_ready.png");
		vr::VRProperties()->SetStringProperty(
			container, vr::Prop_NamedIconPathDeviceReadyAlert_String, "{aapvr}/icons/crystal_controller_status_ready_alert.png");
		vr::VRProperties()->SetStringProperty(
			container, vr::Prop_NamedIconPathDeviceNotReady_String, "{aapvr}/icons/crystal_controller_status_error.png");
		vr::VRProperties()->SetStringProperty(
			container, vr::Prop_NamedIconPathDeviceAlertLow_String, "{aapvr}/icons/crystal_controller_status_ready_low.png");

		// Create the input components.
		vr::VRDriverInput()->CreateScalarComponent(container,
			"/input/trigger/value",
			&components[ComponentTrigger],
			vr::VRScalarType_Absolute,
			vr::VRScalarUnits_NormalizedOneSided);
		vr::VRProperties()->SetInt32Property(
			container, vr::Prop_Axis1Type_Int32, vr::EVRControllerAxisType::k_eControllerAxis_Trigger);
		vr::VRDriverInput()->CreateBooleanComponent(
			container, "/input/trigger/click", &components[ComponentTriggerClick]);
		vr::VRDriverInput()->CreateBooleanComponent(
			container, "/input/trigger/touch", &components[ComponentTriggerTouch]);
		vr::VRDriverInput()->CreateScalarComponent(container,
			"/input/grip/value",
			&components[ComponentGrip],
			vr::VRScalarType_Absolute,
			vr::VRScalarUnits_NormalizedOneSided);
		vr::VRProperties()->SetInt32Property(
			container, vr::Prop_Axis3Type_Int32, vr::EVRControllerAxisType::k_eControllerAxis_Trigger);
		vr::VRDriverInput()->CreateBooleanComponent(
			container, "/input/grip/click", &components[ComponentGripClick]);

		vr::VRDriverInput()->CreateScalarComponent(container,
			"/input/joystick/x",
			&components[ComponentThumbstickX],
			vr::VRScalarType_Absolute,
			vr::VRScalarUnits_NormalizedTwoSided);
		vr::VRDriverInput()->CreateScalarComponent(container,
			"/input/joystick/y",
			&components[ComponentThumbstickY],
			vr::VRScalarType_Absolute,
			vr::VRScalarUnits_NormalizedTwoSided);
		vr::VRProperties()->SetInt32Property(
			container, vr::Prop_Axis2Type_Int32, vr::EVRControllerAxisType::k_eControllerAxis_Joystick);
		vr::VRDriverInput()->CreateBooleanComponent(
			container, "/input/joystick/click", &components[ComponentThumbstickClick]);
		vr::VRDriverInput()->CreateBooleanComponent(
			container, "/input/joystick/touch", &components[ComponentThumbstickTouch]);
		vr::VRDriverInput()->CreateBooleanComponent(
			container, "/input/thumbrest/touch", &components[ComponentThumbrestTouch]);

		// The input profile does not support the system button on the right hand, however it still appears to work
		// in SteamVR to invoke the dashboard. It's a happy accident.
		vr::VRDriverInput()->CreateBooleanComponent(
			container, "/input/system/click", &components[ComponentMenu]);

		vr::VRDriverInput()->CreateBooleanComponent(
			container, isLeft ? "/input/y/click" : "/input/b/click", &components[ComponentButton1]);
		vr::VRDriverInput()->CreateBooleanComponent(
			container, isLeft ? "/input/y/touch" : "/input/b/touch", &components[ComponentButton1Touch]);
		vr::VRDriverInput()->CreateBooleanComponent(
			container, isLeft ? "/input/x/click" : "/input/a/click", &components[ComponentButton2]);
		vr::VRDriverInput()->CreateBooleanComponent(
			container, isLeft ? "/input/x/touch" : "/input/a/touch", &components[ComponentButton2Touch]);

		vr::VRInputComponentHandle_t componentHaptics;
		vr::VRDriverInput()->CreateHapticComponent(container, "/output/haptic", &componentHaptics);

		return vr::VRInitError_None;
	}

	void Deactivate() override {
		deviceIndex = vr::k_unTrackedDeviceIndexInvalid;
	}

	void EnterStandby() override {
	}

	void* GetComponent(const char* pchComponentNameAndVersion) override {
		return nullptr;
	}

	vr::DriverPose_t GetPose() override {
		// This method is not used by SteamVR.
		return {};
	}

	void DebugRequest(const char* pchRequest, char* pchResponseBuffer, uint32_t unResponseBufferSize) override {
		if (unResponseBufferSize >= 1) {
			pchResponseBuffer[0] = 0;
		}
	}

	void BroadcastHapticEvent(const vr::VREvent_HapticVibration_t& data) {
		if (deviceIndex != vr::k_unTrackedDeviceIndexInvalid) {
			const vr::PropertyContainerHandle_t container =
				vr::VRProperties()->TrackedDeviceToPropertyContainer(deviceIndex);

			// Only pick the events applicable to us.
			if (container == data.containerHandle) {
				shared_lock_guard<std::shared_mutex> lock(PimaxCommon::pvrLock);
				pvr_triggerHapticPulse(PimaxCommon::GetPvrSession(),
					role == vr::TrackedControllerRole_LeftHand ? pvrTrackedDevice_LeftController : pvrTrackedDevice_RightController,
					data.fAmplitude,
					data.fDurationSeconds > 0.02f ? data.fDurationSeconds : 0.02f,
					data.fFrequency);
			}
		}
	}

	void UpdateInputState(const pvrInputState& inputState) {
		const auto pvrNow = PimaxCommon::GetPvrTime();
		const auto side = role == vr::TrackedControllerRole_LeftHand ? 0 : 1;

		if (deviceIndex != vr::k_unTrackedDeviceIndexInvalid) {
			const vr::PropertyContainerHandle_t container =
				vr::VRProperties()->TrackedDeviceToPropertyContainer(deviceIndex);

			const auto timeOffset = inputState.TimeInSeconds - pvrNow;

			// Update the state of each input component.
			vr::VRDriverInput()->UpdateScalarComponent(
				components[ComponentTrigger], inputState.Trigger[side], timeOffset);
			vr::VRDriverInput()->UpdateBooleanComponent(
				components[ComponentTriggerClick], inputState.HandButtons[side] & pvrButton_Trigger, timeOffset);
			vr::VRDriverInput()->UpdateBooleanComponent(
				components[ComponentTriggerTouch], inputState.HandTouches[side] & pvrButton_Trigger, timeOffset);
			vr::VRDriverInput()->UpdateScalarComponent(
				components[ComponentGrip], inputState.Grip[side], timeOffset);
			vr::VRDriverInput()->UpdateBooleanComponent(
				components[ComponentGripClick], inputState.HandButtons[side] & pvrButton_Grip, timeOffset);

			vr::VRDriverInput()->UpdateScalarComponent(
				components[ComponentThumbstickX], inputState.JoyStick[side].x, timeOffset);
			vr::VRDriverInput()->UpdateScalarComponent(
				components[ComponentThumbstickY], inputState.JoyStick[side].y, timeOffset);
			vr::VRDriverInput()->UpdateBooleanComponent(
				components[ComponentThumbstickClick], inputState.HandButtons[side] & pvrButton_JoyStick, timeOffset);
			vr::VRDriverInput()->UpdateBooleanComponent(
				components[ComponentThumbstickTouch], inputState.HandTouches[side] & pvrButton_JoyStick, timeOffset);
			vr::VRDriverInput()->UpdateBooleanComponent(
				components[ComponentThumbrestTouch], inputState.HandTouches[side] & pvrButton_TouchPad, timeOffset);

			vr::VRDriverInput()->UpdateBooleanComponent(
				components[ComponentButton1], inputState.HandButtons[side] & pvrButton_B, timeOffset);
			vr::VRDriverInput()->UpdateBooleanComponent(
				components[ComponentButton2], inputState.HandButtons[side] & pvrButton_A, timeOffset);
			vr::VRDriverInput()->UpdateBooleanComponent(
				components[ComponentButton1Touch], inputState.HandTouches[side] & pvrButton_B, timeOffset);
			vr::VRDriverInput()->UpdateBooleanComponent(
				components[ComponentButton2Touch], inputState.HandTouches[side] & pvrButton_A, timeOffset);
			vr::VRDriverInput()->UpdateBooleanComponent(
				components[ComponentMenu], inputState.HandButtons[side] & pvrButton_ApplicationMenu, timeOffset);

			// Update the battery level.
			shared_lock_guard<std::shared_mutex> lock(PimaxCommon::pvrLock);
			const int batteryPercentage = pvr_getTrackedDeviceIntProperty(
				PimaxCommon::GetPvrSession(),
				role == vr::TrackedControllerRole_LeftHand ? pvrTrackedDevice_LeftController : pvrTrackedDevice_RightController,
				pvrTrackedDeviceProp_BatteryPercent_int,
				-1);
			if (batteryPercentage > 0) {
				vr::VRProperties()->SetFloatProperty(
					container, vr::Prop_DeviceBatteryPercentage_Float, batteryPercentage / 100.f);
				vr::VRProperties()->SetBoolProperty(
					container, vr::Prop_DeviceProvidesBatteryStatus_Bool, true);
			}
		}
	}

	void UpdateTrackingState(const pvrPoseStatef& poseState) {
		const auto pvrNow = PimaxCommon::GetPvrTime();

		vr::DriverPose_t pose = {};
		pose.qWorldFromDriverRotation.w = pose.qDriverFromHeadRotation.w = pose.qRotation.w = 1.0;
		if (deviceIndex != vr::k_unTrackedDeviceIndexInvalid) {
			isConnected = isConnected || (poseState.StatusFlags & pvrStatus_OrientationTracked);
			pose.deviceIsConnected = isConnected;
			pose.result = vr::TrackingResult_Running_OutOfRange;

			if (isConnected) {
				pose.vecPosition[0] = poseState.ThePose.Position.x;
				pose.vecPosition[1] = poseState.ThePose.Position.y;
				pose.vecPosition[2] = poseState.ThePose.Position.z;
				pose.qRotation.x = poseState.ThePose.Orientation.x;
				pose.qRotation.y = poseState.ThePose.Orientation.y;
				pose.qRotation.z = poseState.ThePose.Orientation.z;
				pose.qRotation.w = poseState.ThePose.Orientation.w;

				pose.vecVelocity[0] = poseState.LinearVelocity.x;
				pose.vecVelocity[1] = poseState.LinearVelocity.y;
				pose.vecVelocity[2] = poseState.LinearVelocity.z;
				if (poseState.StatusFlags & pvrStatus_OrientationTracked) {
					angularVelocityEstimator.Update(poseState.TimeInSeconds, pose.qRotation, poseState.AngularVelocity, pose.vecAngularVelocity);
				} else {
					angularVelocityEstimator.Reset();
				}

				// Add the offset to align with the controller model.
				DirectX::XMVECTOR position, orientation, scale;
				DirectX::XMMatrixDecompose(&scale, &orientation, &position, poseOffset);
				pose.vecDriverFromHeadTranslation[0] = DirectX::XMVectorGetX(position);
				pose.vecDriverFromHeadTranslation[1] = DirectX::XMVectorGetY(position);
				pose.vecDriverFromHeadTranslation[2] = DirectX::XMVectorGetZ(position);
				pose.qDriverFromHeadRotation.x = DirectX::XMVectorGetX(orientation);
				pose.qDriverFromHeadRotation.y = DirectX::XMVectorGetY(orientation);
				pose.qDriverFromHeadRotation.z = DirectX::XMVectorGetZ(orientation);
				pose.qDriverFromHeadRotation.w = DirectX::XMVectorGetW(orientation);

				pose.poseTimeOffset = poseState.TimeInSeconds - pvrNow;

				pose.poseIsValid = true;
				pose.result = vr::TrackingResult_Running_OK;
			}
			vr::VRServerDriverHost()->TrackedDevicePoseUpdated(deviceIndex, pose, sizeof(pose));
		}
	}

	void Disconnect() {
		vr::DriverPose_t pose = {};
		pose.qWorldFromDriverRotation.w = pose.qDriverFromHeadRotation.w = pose.qRotation.w = 1.0;
		isConnected = false;
		angularVelocityEstimator.Reset();
		pose.result = vr::TrackingResult_Running_OutOfRange;
		vr::VRServerDriverHost()->TrackedDevicePoseUpdated(deviceIndex, pose, sizeof(pose));
	}

private:
	enum Components {
		ComponentTrigger,
		ComponentTriggerClick,
		ComponentTriggerTouch,
		ComponentGrip,
		ComponentGripClick,
		ComponentThumbstickX,
		ComponentThumbstickY,
		ComponentThumbstickClick,
		ComponentThumbstickTouch,
		ComponentThumbrestTouch,
		ComponentButton1,
		ComponentButton1Touch,
		ComponentButton2,
		ComponentButton2Touch,
		ComponentMenu,

		ComponentCount,
	};

	const vr::ETrackedControllerRole role;
	vr::TrackedDeviceIndex_t deviceIndex = vr::k_unTrackedDeviceIndexInvalid;
	vr::VRInputComponentHandle_t components[ComponentCount] = {};
	bool isConnected = false;

	DirectX::XMMATRIX poseOffset = DirectX::XMMatrixIdentity();
	LocalAngularVelocityEstimator angularVelocityEstimator;
};


static std::unique_ptr<PimaxCrystalControllerDriver> s_controllerDriver[2];
static std::shared_mutex s_controllerDriverMutex;
static std::unique_ptr<PimaxCamera> s_cameraDriver;

PimaxSlamDriver::PimaxSlamDriver() {
	// Setting up the camera component must be done early, prior to any GetComponent().
	s_cameraDriver = PimaxCamera::TryCreatePassthrough();
}

bool PimaxSlamDriver::IsDesiredHeadset(std::string model, vr::PropertyContainerHandle_t container) {
	return true;
}

Config::BaseHeadsetConfig& PimaxSlamDriver::GetConfig(){
	return GetHeadsetConfig();
}

Config::BaseHeadsetConfig& PimaxSlamDriver::GetConfigOld(){
	return GetHeadsetConfigOld();
}

void PimaxSlamDriver::PosTrackedDeviceGetComponent(const char*& pchComponentNameAndVersion, void*& returnComponent) {
	BaseHeadsetShim::PosTrackedDeviceGetComponent(pchComponentNameAndVersion, returnComponent);
	if (strcmp(pchComponentNameAndVersion, vr::IVRCameraComponent_Version) == 0 && s_cameraDriver) {
		returnComponent = s_cameraDriver.get();
	}
}

void PimaxSlamDriver::PosTrackedDeviceActivate(uint32_t& unObjectId, vr::EVRInitError& returnValue) {
	vr::PropertyContainerHandle_t container = vr::VRProperties()->TrackedDeviceToPropertyContainer(unObjectId);

	vr::VRProperties()->SetStringProperty(container, vr::Prop_TrackingSystemName_String, "aapvr");
	vr::VRProperties()->SetStringProperty(container, vr::Prop_ManufacturerName_String, "Pimax");
	vr::VRProperties()->SetStringProperty(container, vr::Prop_ModelNumber_String, GetHmdInfo().ProductName);
	vr::VRProperties()->SetStringProperty(container, vr::Prop_RenderModelName_String, "generic_hmd");
	if(k_UniverseId){
		vr::VRProperties()->SetUint64Property(container, vr::Prop_CurrentUniverseId_Uint64, k_UniverseId);
	}

	vr::VRProperties()->SetStringProperty(
		container, vr::Prop_InputProfilePath_String, ("{" + driverConfigLoader.info.driverName + "}/input/pimaxhmd_profile.json").c_str());
	vr::VRDriverInput()->CreateBooleanComponent(
		container, "/input/system/click", &inputComponents[ComponentSystemClick]);
	vr::VRDriverInput()->CreateBooleanComponent(container, "/input/tap/click", &inputComponents[ComponentTap]);
	
	shared_lock_guard<std::shared_mutex> lock(PimaxCommon::pvrLock);
	
	// We need to set this config value before UpdateSettings() runs.
	// This is only necessary when using the PimaxDistortionProfile.
	pvr_setIntConfig(GetPvrSession(), "view_rotation_fix", GetConfig().parallelProjection);

	// We need to set the mesh values before UpdateSettings() runs.
	if (GetConfig().hiddenArea.enable && GetConfig().hiddenArea.autoHiddenArea) {
		SetVisibilityMeshes();
	}

	if (HasEyeTracking()) {
		eyeTrackingOutput.Initialize();
	}

	if (s_cameraDriver) {
		s_cameraDriver->Activate(unObjectId);
	}

	returnValue = vr::VRInitError_None;
	BaseHeadsetShim::PosTrackedDeviceActivate(unObjectId, returnValue);
}

void PimaxSlamDriver::SubDeactivate() {
	StopPvrTracking();
	StopEyeTracking();
	pimaxHandTracking.Stop();
}

void PimaxSlamDriver::RunFrame() {
	if(!isActive){
		// don't do anything if not the active device
		return;
	}
	shared_lock_guard<std::shared_mutex> lock(PimaxCommon::pvrLock);
	
	if (driverConfig.hasBeenUpdated) {
		// We need to set this config value before UpdateSettings() runs.
		// This is only necessary when using the PimaxDistortionProfile.
		pvr_setIntConfig(GetPvrSession(), "view_rotation_fix", GetConfig().parallelProjection);
	}

	if (driverConfig.hasBeenUpdated &&
		(GetConfig().hiddenArea != GetConfigOld().hiddenArea || GetConfigOld().disableEye != GetConfig().disableEye)) {
		// We need to set the mesh values before UpdateSettings() runs.
		if (GetConfig().hiddenArea.enable && GetConfig().hiddenArea.autoHiddenArea) {
			SetVisibilityMeshes();
		}
	}

	BaseHeadsetShim::RunFrame();

	// Make sure to run BaseHeadsetShim::RunFrame() for housekeeping before checking for lost connection.
	if (CheckPvrDeviceLost()) {
		StopPvrTracking();
		StopEyeTracking();
		return;
	}

	StartPvrTracking();

	

	// Update eye tracking.
	if (HasEyeTracking() && GetConfig().enableEyeTracking) {
		StartEyeTracking();
	}
	else {
		StopEyeTracking();
	}
	eyeTrackingOutput.ipd = (float)(GetConfig().ipd + GetConfig().ipdOffset);
	eyeTrackingOutput.RunFrame();

	

	if (s_cameraDriver) {
		s_cameraDriver->RunFrame();
	}
}

void PimaxSlamDriver::RunPvrBackground() {
	pvr_setIntConfig(GetPvrSession(), "view_rotation_fix", GetConfig().parallelProjection);
	
	// Update controller state and buttons.
	pvrInputState inputState = {};
	pvr_getInputState(GetPvrSession(), &inputState);

	for (uint32_t side = 0; side < 2; side++) {
		// Detect controllers.
		const auto controllerType = pvr_getTrackedDeviceStringPropertyHelper(
			GetPvrSession(),
			side == 0 ? pvrTrackedDevice_LeftController : pvrTrackedDevice_RightController,
			pvrTrackedDeviceProp_ControllerType_String);
		const bool isActive = !controllerType.empty();
		{
			// Protects creation of s_controllerDriver[] and setting the isConnected flag inside PimaxCrystalControllerDriver.
			std::unique_lock lock(s_controllerDriverMutex);

			if (isActive) {
				if (!s_controllerDriver[side]) {
					const bool isPimaxController = controllerType == "pimax_crystal";
					if (isPimaxController) {
						s_controllerDriver[side] = std::make_unique<PimaxCrystalControllerDriver>(
							side == 0 ? vr::TrackedControllerRole_LeftHand : vr::TrackedControllerRole_RightHand);

						vr::VRServerDriverHost()->TrackedDeviceAdded(
							side == 0 ? "PIMAXLEFT" : "PIMAXRIGHT", vr::TrackedDeviceClass_Controller, s_controllerDriver[side].get());
					}
				}
			}
			else if (s_controllerDriver[side]) {
				s_controllerDriver[side]->Disconnect();
			}
		}

		if (s_controllerDriver[side]) {
			s_controllerDriver[side]->UpdateInputState(inputState);
		}
	}
	
	// Update the hand tracking state.
	pimaxHandTracking.RunBackground();

	// Update proximity sensor.
	pvrHmdStatus hmdStatus = {};
	if(GetConfig().proximitySensorType == Config::ProximitySensorType::ProximitySensorTypeHardware){
		pvrHmdStatus hmdStatus = {};
		pvr_getHmdStatus(GetPvrSession(), &hmdStatus);
		if(inputComponents[ComponentProximity]){
			SetProximity(hmdStatus.HmdMounted);
		}
	}
	// Update the buttons state.
	bool systemClick = false, doubleTap = false;
	GetHmdButtonsState(systemClick, doubleTap);
	if(inputComponents[ComponentSystemClick]){
		vr::VRDriverInput()->UpdateBooleanComponent(inputComponents[ComponentSystemClick], systemClick, 0);
	}
	if(inputComponents[ComponentTap]){
		vr::VRDriverInput()->UpdateBooleanComponent(inputComponents[ComponentTap], doubleTap, 0);
	}
	
	
	if(GetInfo().headsetType == Config::HeadsetType::CrystalOG){
		// Update the battery level (Crystal OG).
		const vr::PropertyContainerHandle_t container = vr::VRProperties()->TrackedDeviceToPropertyContainer(deviceIndex);
		const int batteryPercentage = pvr_getTrackedDeviceIntProperty(
			GetPvrSession(), pvrTrackedDevice_HMD, pvrTrackedDeviceProp_BatteryPercent_int, -1);
		if (batteryPercentage > 0) {
			vr::VRProperties()->SetFloatProperty(container, vr::Prop_DeviceBatteryPercentage_Float, batteryPercentage / 100.f);
			vr::VRProperties()->SetBoolProperty(container, vr::Prop_DeviceProvidesBatteryStatus_Bool, true);
		}
	}

	PollMagicAttach();
}

void PimaxSlamDriver::HandleEvent(const vr::VREvent_t& event) {
	switch (event.eventType) {
	case vr::VREvent_Input_HapticVibration:
		// CustomHeadsetDeviceProvider invokes this call back from the same context as RunFrame(). No need to acquire s_controllerDriverMutex.
		for (uint32_t side = 0; side < 2; side++) {
			if (s_controllerDriver[side]) {
				s_controllerDriver[side]->BroadcastHapticEvent(event.data.hapticVibration);
			}
		}
		break;
	case vr::VREvent_SceneApplicationChanged:
		SetSceneApplicationProcess(event.data.process.pid);
		break;
	}
}

void PimaxSlamDriver::StartPvrTracking() {
	shared_lock_guard<std::shared_mutex> lock(PimaxCommon::pvrLock);
	if (GetPvrSession() && !pvrTrackingRunning.exchange(true) ) {
		DriverLog("Starting PVR tracking thread");
		pvrTrackingThread = std::thread(&PimaxSlamDriver::PvrTrackingThread, this);
	}
}

void PimaxSlamDriver::StopPvrTracking() {
	if (pvrTrackingRunning.exchange(false) && pvrTrackingThread.joinable()) {
		DriverLog("Stopping PVR tracking thread");
		pvrTrackingThread.join();
		pvrTrackingThread = {};
	}
}

void PimaxSlamDriver::PvrTrackingThread() {
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);

	const HANDLE timer = CreateWaitableTimer(nullptr, false, nullptr);
	const LARGE_INTEGER noDelay = {};
	// TODO: Make sure this is a reasonable value. 500Hz is quite high, but it doesn't seem to largely increase CPU/GPU utilization.
	const LONG periodMs = 2;
	SetWaitableTimer(timer, &noDelay, periodMs, nullptr, nullptr, true);
	
	bool hasRecentered = false;
	double trackingSinceTime = 0;
	LocalAngularVelocityEstimator headAngularVelocity;
	LinearVelocityEstimator headLinearVelocity;

	while (true) {
		WaitForSingleObject(timer, 100);
		if (!pvrTrackingRunning) {
			break;
		}

		const auto pvrNow = GetPvrTime();

		pvrTrackingState trackingState = {};
		{
			shared_lock_guard<std::shared_mutex> lock(PimaxCommon::pvrLock);
			pvr_getTrackingState(GetPvrSession(), pvrNow, &trackingState);
		}
		
		if((trackingState.HeadPose.StatusFlags & 2) == 0 || trackingSinceTime == 0){
			// reset whenever the headset is not in 6dof mode
			trackingSinceTime = pvrNow;
		}
		
		// Recenter after fully tracking for two seconds
		bool justRecentered = false;
		if(!hasRecentered && GetHeadsetConfig().recenterPimaxPlayspace && pvrNow - trackingSinceTime > 2){
			// Doing an auto-recenter is not ideal, but it's better than PVR spawning us in the middle of nowhere.
			// Players tend to start from a similar location at every boot.
			pvr_setTrackingOriginType(GetPvrSession(), pvrTrackingOrigin_FloorLevel);
			pvr_recenterTrackingOrigin(GetPvrSession());
			DriverLog("Recentered PVR tracking");
			hasRecentered = true;
			justRecentered = true;
		}

		// Update the headset pose.
		{
			vr::DriverPose_t pose = {};
			pose.qWorldFromDriverRotation.w = pose.qDriverFromHeadRotation.w = pose.qRotation.w = 1.0;
			pose.deviceIsConnected = true;
			pose.result = vr::TrackingResult_Running_OutOfRange;
			if (trackingState.HeadPose.StatusFlags & pvrStatus_OrientationTracked) {
				pose.vecPosition[0] = trackingState.HeadPose.ThePose.Position.x;
				pose.vecPosition[1] = trackingState.HeadPose.ThePose.Position.y;
				pose.vecPosition[2] = trackingState.HeadPose.ThePose.Position.z;
				pose.qRotation.x = trackingState.HeadPose.ThePose.Orientation.x;
				pose.qRotation.y = trackingState.HeadPose.ThePose.Orientation.y;
				pose.qRotation.z = trackingState.HeadPose.ThePose.Orientation.z;
				pose.qRotation.w = trackingState.HeadPose.ThePose.Orientation.w;

				if (trackingState.HeadPose.StatusFlags & pvrStatus_PositionTracked) {
					headLinearVelocity.Update(trackingState.HeadPose.TimeInSeconds, pose.vecPosition, pose.vecVelocity);
				} else {
					headLinearVelocity.Reset();
				}

				headAngularVelocity.Update(trackingState.HeadPose.TimeInSeconds, pose.qRotation, trackingState.HeadPose.AngularVelocity, pose.vecAngularVelocity);

				pose.poseTimeOffset = trackingState.HeadPose.TimeInSeconds - pvrNow;

				pose.poseIsValid = true;
				pose.result = vr::TrackingResult_Running_OK;
			} else {
				headAngularVelocity.Reset();
				headLinearVelocity.Reset();
			}
			if (justRecentered) {
				headAngularVelocity.Reset();
				headLinearVelocity.Reset();
			}
			vr::VRServerDriverHost()->TrackedDevicePoseUpdated(deviceIndex, pose, sizeof(pose));
		}

		{
			std::shared_lock lock(s_controllerDriverMutex);

			for (uint32_t side = 0; side < 2; side++) {
				if (s_controllerDriver[side]) {
					s_controllerDriver[side]->UpdateTrackingState(trackingState.HandPoses[side]);
				}
			}
		}

		// Update the hand tracking state.
		pimaxHandTracking.RunFrame();
	}

	CloseHandle(timer);

	DriverLog("PVR tracking thread stopped");
}

#endif // PVR_EXISTS
